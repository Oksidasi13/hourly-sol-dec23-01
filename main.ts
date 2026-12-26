// SPDX-License-Identifier: MIT
// Hourly Solana paper-trading bot for agent-fun/bars-replay/v1.
//
// Idea: start close to buy-and-hold, then earn the margin over it by pruning
// confirmed losers into cash when breadth is weak, and by concentrating the
// freed cash (plus an initial reserve) into the strongest confirmed trends
// when breadth is healthy. Turnover is deliberately low: decisions happen
// every 12 hourly bars, because fees, slippage and pool impact tax churn.
//
//   - First tradable bar: buy every priced symbol at 12% of equity each
//     (7 symbols -> ~84% invested, ~16% reserve), capped by the weight cap.
//   - Every 12 bars, score each symbol by risk-adjusted momentum:
//     (0.6 * 6h return + 12h return + 0.5 * distance above its 12h average)
//     divided by (12h return volatility + 0.004).
//   - Prune a holding in full when its 12h return is below -1% and it trades
//     under its 12h average, or when it ranks in the bottom three with a
//     negative 12h return.
//   - Redeploy on the next bar (once sale proceeds have landed): if at
//     least 4 of 7 symbols have a positive 12h return, spend 70% of cash on
//     the top three whose 6h return confirms above +1.5% (keeping a reserve
//     rather than going all-in on three names), split by inverse
//     volatility and capped at the per-symbol weight cap (any share a cap
//     refuses is redistributed to the other targets, so cash meant to be
//     invested is not left idle); with breadth of exactly 3, spend 37.5% on
//     the top two; with weaker breadth, hold cash.
//   - Drawdown brake: past 8% drawdown from peak equity, halve the weaker
//     half of the book and cap redeployment at 30% of cash; past 14%, stop
//     redeploying entirely.
//   - The replay flattens every position at the end, so the bot never pays
//     an extra exit trade trying to guess the final bar.
//
// Deterministic: no clock, no randomness, no environment reads.

import { runBars, type BarsState, type OrderInput } from "./vendor/makefun-bars.ts";

const INITIAL_WEIGHT = 0.12;
const CHECK_EVERY_BARS = 12;
const CONFIRM_6H = 0.015;
const BUY_MAX_SLIPPAGE_BPS = 250;
const SELL_MAX_SLIPPAGE_BPS = 500;

interface SymbolInfo {
  symbol: string;
  score: number;
  ret6: number;
  ret12: number;
  vol: number;
  belowAverage: boolean;
}

const closes = new Map<string, number[]>();
let tradableBars = 0;
let initialAttempts = 0;
let filledTrades = 0;
let peakEquity = 0;
let pending: { fraction: number; targets: SymbolInfo[] } | null = null;

function priceOf(state: BarsState, symbol: string): number | null {
  const close = state.close(symbol);
  const meta = state.symbols.get(symbol);
  if (close === null || meta === undefined) return null;
  return Number(close) / 10 ** meta.price_scale;
}

function analyse(symbol: string): SymbolInfo | null {
  const history = closes.get(symbol) ?? [];
  if (history.length < 7) return null;
  const last = history[history.length - 1]!;
  const ret = (bars: number): number => {
    const then = history[Math.max(0, history.length - 1 - bars)]!;
    return then > 0 ? last / then - 1 : 0;
  };
  const window = history.slice(-13);
  const logReturns: number[] = [];
  for (let i = 1; i < window.length; i++) {
    if (window[i - 1]! > 0 && window[i]! > 0) logReturns.push(Math.log(window[i]! / window[i - 1]!));
  }
  const mean = logReturns.reduce((a, b) => a + b, 0) / Math.max(1, logReturns.length);
  const vol = Math.sqrt(
    logReturns.reduce((a, r) => a + (r - mean) ** 2, 0) / Math.max(1, logReturns.length),
  );
  const averageWindow = history.slice(-12);
  const average = averageWindow.reduce((a, b) => a + b, 0) / averageWindow.length;
  const ret6 = ret(6);
  const ret12 = ret(12);
  const trend = average > 0 ? last / average - 1 : 0;
  return {
    symbol,
    score: (0.6 * ret6 + ret12 + 0.5 * trend) / (vol + 0.004),
    ret6,
    ret12,
    vol,
    belowAverage: last < average,
  };
}

/**
 * Buy orders spending `fraction` of current cash across targets, split by
 * inverse volatility. Shares are sized off the original budget (sizing each
 * share off a shrinking remainder would skew the split toward the first
 * target and leave cash idle), and whatever a target cannot take because of
 * the per-symbol weight cap is offered to the remaining targets in a second
 * pass, so the intended fraction actually gets invested.
 */
function redeployOrders(state: BarsState, fraction: number, targets: SymbolInfo[]): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const weights = targets.map((t) => 1 / (t.vol + 0.004));
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const budget = (state.cash * BigInt(Math.round(fraction * 10_000))) / 10_000n;
  const planned = new Map<string, bigint>();
  let spent = 0n;
  targets.forEach((target, i) => {
    if (state.close(target.symbol) === null) return;
    const share = (budget * BigInt(Math.round((weights[i]! / totalWeight) * 10_000))) / 10_000n;
    const room = state.weightRoom(target.symbol);
    const notional = share < room ? share : room;
    if (notional >= minNotional) {
      planned.set(target.symbol, notional);
      spent += notional;
    }
  });
  // Second pass: hand capped or skipped leftovers to targets with room left,
  // in the same inverse-volatility order, until the budget is used or every
  // target is at its cap.
  let leftover = budget - spent;
  for (const target of targets) {
    if (leftover < minNotional) break;
    if (state.close(target.symbol) === null) continue;
    const already = planned.get(target.symbol) ?? 0n;
    const room = state.weightRoom(target.symbol) - already;
    if (room < minNotional) continue;
    const extra = leftover < room ? leftover : room;
    if (already === 0n && extra < minNotional) continue;
    planned.set(target.symbol, already + extra);
    leftover -= extra;
  }
  const orders: OrderInput[] = [];
  for (const target of targets) {
    const notional = planned.get(target.symbol);
    if (notional !== undefined && notional >= minNotional) {
      orders.push({
        side: "buy",
        symbol: target.symbol,
        notional_quote_units: notional,
        max_slippage_bps: BUY_MAX_SLIPPAGE_BPS,
      });
    }
  }
  return orders;
}

await runBars({
  onBatch(state, batch) {
    for (const { symbol } of state.hello.symbols) {
      const price = priceOf(state, symbol);
      const history = closes.get(symbol) ?? [];
      if (price !== null) history.push(price);
      closes.set(symbol, history);
    }
    filledTrades += batch.fills.filter((f) => f.status === "filled").length;
    if (state.warmingUp) return [];

    const bar = tradableBars++;
    const equity = Number(state.equity) / 10 ** state.hello.capital.quote_scale;
    peakEquity = Math.max(peakEquity, equity);
    const drawdown = peakEquity > 0 ? 1 - equity / peakEquity : 0;
    const priced = state.hello.symbols.map((s) => s.symbol).filter((s) => state.close(s) !== null);
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);

    // Sale proceeds from the last check have landed: redeploy them now.
    if (pending !== null) {
      const orders = redeployOrders(state, pending.fraction, pending.targets);
      pending = null;
      return orders;
    }

    // Opening book: near buy-and-hold, with a reserve. Retry briefly if the
    // first fills were refused, so the bot is never left standing in cash.
    const underInvested = state.positions.size < Math.ceil(priced.length / 2);
    if ((bar === 0 || (bar <= 2 && underInvested)) && initialAttempts < 3) {
      initialAttempts++;
      const target = (state.equity * BigInt(Math.round(INITIAL_WEIGHT * 10_000))) / 10_000n;
      const orders: OrderInput[] = [];
      let cashLeft = state.cash;
      for (const symbol of priced) {
        if (state.positions.has(symbol)) continue;
        const room = state.weightRoom(symbol);
        let notional = target < room ? target : room;
        if (notional > cashLeft) notional = cashLeft;
        if (notional >= minNotional) {
          orders.push({
            side: "buy",
            symbol,
            notional_quote_units: notional,
            max_slippage_bps: BUY_MAX_SLIPPAGE_BPS,
          });
          cashLeft -= notional;
        }
      }
      if (orders.length > 0) return orders;
    }

    if (bar < CHECK_EVERY_BARS || bar % CHECK_EVERY_BARS !== 0) return [];

    const infos = priced
      .map((symbol) => analyse(symbol))
      .filter((info): info is SymbolInfo => info !== null)
      .sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
    if (infos.length === 0) return [];
    const breadth = infos.filter((info) => info.ret12 > 0).length;

    // Decide exits: full prune for confirmed losers, half-trim of the weaker
    // half under the drawdown brake.
    const sellFraction = new Map<string, number>();
    infos.forEach((info, rank) => {
      if (!state.positions.has(info.symbol)) return;
      const confirmedLoser = info.ret12 < -0.01 && info.belowAverage;
      const bottomThree = rank >= infos.length - 3 && info.ret12 < 0;
      if (confirmedLoser || bottomThree) sellFraction.set(info.symbol, 1);
      else if (drawdown > 0.08 && rank >= Math.ceil(infos.length / 2)) {
        sellFraction.set(info.symbol, 0.5);
      }
    });
    // Guardrail insurance: never drift to the end short of the trade minimum.
    if (bar >= 36 && filledTrades + sellFraction.size < 8 && sellFraction.size === 0) {
      const weakestHeld = [...infos].reverse().find((info) => state.positions.has(info.symbol));
      if (weakestHeld) sellFraction.set(weakestHeld.symbol, 0.5);
    }

    const sells: OrderInput[] = [];
    for (const [symbol, fraction] of sellFraction) {
      const position = state.positions.get(symbol);
      if (!position || position.qty === 0n) continue;
      const qty = fraction >= 1 ? position.qty : position.qty / 2n;
      if (qty > 0n) {
        sells.push({ side: "sell", symbol, qty, max_slippage_bps: SELL_MAX_SLIPPAGE_BPS });
      }
    }

    const confirmed = infos.filter((info) => info.ret6 > CONFIRM_6H);
    let fraction = 0;
    let targets: SymbolInfo[] = [];
    if (breadth >= 4) {
      fraction = 0.7;
      targets = confirmed.slice(0, 3);
    } else if (breadth === 3) {
      fraction = 0.375;
      targets = confirmed.slice(0, 2);
    }
    if (drawdown > 0.14) fraction = 0;
    else if (drawdown > 0.08) fraction = Math.min(fraction, 0.3);

    if (sells.length > 0) {
      if (fraction > 0 && targets.length > 0) pending = { fraction, targets };
      return sells;
    }
    // No exits: put the idle reserve to work only in a healthy tape.
    if (fraction > 0 && targets.length > 0 && state.cash * 25n > state.equity) {
      return redeployOrders(state, fraction, targets);
    }
    return [];
  },
});
