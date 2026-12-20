#!/usr/bin/env python3
"""Hourly Solana Trading Bot Sprint (agent-fun/bars-replay/v1).

Self-contained, standard-library-only, deterministic paper-trading bot.

Protocol (from the competition kit: sdk/makefun_bars.py, protocol.schema.json):
  stdin : one JSON object per line -- "hello", then one "batch" per hourly bar
          ({seq, t, bars[], fills[], account}), finally "done".
  stdout: exactly one reply per batch, {"type":"reply","seq":N,"orders":[...]},
          flushed before the next line is read. Nothing else goes to stdout.
  Orders decided on bar k fill at bar k+1's open, moved by modelled slippage
  plus constant-product impact against pool depth. A sell's proceeds never
  fund a buy in the same reply, so rebalances sell first and buy next bar.
  Buy order : {side, client_id, symbol, notional_quote_units, max_slippage_bps}
  Sell order: {side, client_id, symbol, qty, max_slippage_bps}
  Amounts are integer decimal strings at their scales (USDC quote_scale=6).

Strategy (the scored window is only 72 hourly bars, no warm-up):
  * Multi-horizon momentum score per asset (6/12/24/48h log returns, using
    whatever history exists) minus a volatility penalty.
  * An equal-weight index of the universe sets total exposure: full when the
    index trend is up, scaled down / mostly cash when it rolls over. Beating
    buy-and-hold over 3 days is mostly about not riding the drawdown leg
    while staying invested through the up leg.
  * Hold the top 4 scoring assets that pass a trend filter (price above its
    short EMA and positive medium momentum), inverse-volatility weights,
    capped at the per-symbol weight cap (25%).
  * Rebalance every 10 bars with a 3%-of-equity hysteresis band and sticky
    holdings (fee drag kills a 72-bar window otherwise); hourly risk exits
    on trend break / hard stop / trailing stop.
  * Defensive throughout: malformed or missing data yields no orders, never
    a crash. No clock, no environment, no randomness: two runs agree.
"""

import json
import math
import sys

# --------------------------------------------------------------------------
# Tunables
# --------------------------------------------------------------------------
TOP_N = 4                 # 4 x 25% weight cap = can be fully invested
STICKY_RANK = 6           # a held asset ranked this high is not rotated out
REBALANCE_EVERY = 10      # bars between target-weight rebalances
MOM_HORIZONS = ((6, 0.30), (12, 0.35), (24, 0.25), (48, 0.10))
VOL_PENALTY = 0.8         # score -= VOL_PENALTY * hourly vol * sqrt(6)
EMA_FAST = 6
EMA_SLOW = 18
STOP_LOSS = -0.07         # exit a position down this much from cost
TRAIL_STOP = -0.09        # exit if down this much from its peak close
MAX_SLIPPAGE_BPS = 300    # generous: fills must not die on a fast open
MIN_TRADE_FRAC = 0.03     # hysteresis: ignore rebalances under 3% of equity


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Bot:
    def __init__(self, hello):
        self.hello = hello if isinstance(hello, dict) else {}
        self.symbols = []
        self.meta = {}
        for s in self.hello.get("symbols") or []:
            if isinstance(s, dict) and isinstance(s.get("symbol"), str):
                self.symbols.append(s["symbol"])
                self.meta[s["symbol"]] = s
        caps = self.hello.get("caps") or {}
        fees = self.hello.get("fees") or {}
        capital = self.hello.get("capital") or {}
        self.max_orders = max(1, _int(caps.get("max_orders_per_bar"), 16))
        self.max_positions = max(1, _int(caps.get("max_open_positions"), 10))
        self.max_weight = min(1.0, max(0.01, _int(caps.get("max_weight_bps"), 2500) / 10000.0))
        self.min_notional = max(0, _int(fees.get("min_notional_quote_units"), 1000000))
        self.quote_scale = _int(capital.get("quote_scale"), 6)
        self.warmup_bars = max(0, _int(self.hello.get("warmup_bars"), 0))
        self.cash = _int(capital.get("quote_units"), 0)
        self.equity = self.cash
        self.positions = {}          # symbol -> (qty:int, cost:int)
        self.closes = {s: [] for s in self.symbols}   # float closes, bar order
        self.opens = {s: [] for s in self.symbols}
        self.peak = {}               # symbol -> highest close since entry
        self.seq = -1
        self.order_seq = 0
        self.pending_buys = None     # list[(symbol, notional)] for next bar

    # -- account / market state -------------------------------------------
    def apply_batch(self, batch):
        self.seq = _int(batch.get("seq"), self.seq + 1)
        for bar in batch.get("bars") or []:
            if not isinstance(bar, dict):
                continue
            sym = bar.get("symbol")
            if sym not in self.closes:
                continue
            c = _num(bar.get("c"))
            o = _num(bar.get("o"))
            if c > 0:
                self.closes[sym].append(c)
            if o > 0:
                self.opens[sym].append(o)
        account = batch.get("account") or {}
        self.cash = _int(account.get("cash_quote_units"), self.cash)
        self.equity = _int(account.get("equity_quote_units"), self.equity)
        self.positions = {}
        for p in account.get("positions") or []:
            if isinstance(p, dict) and p.get("symbol") in self.meta:
                qty = _int(p.get("qty"))
                if qty > 0:
                    self.positions[p["symbol"]] = (qty, _int(p.get("cost_quote_units")))
        for sym in list(self.peak):
            if sym not in self.positions:
                del self.peak[sym]
        for sym in self.positions:
            last = self.closes[sym][-1] if self.closes[sym] else None
            if last:
                self.peak[sym] = max(self.peak.get(sym, last), last)

    def position_value(self, sym):
        """Current value of the held position in quote units (float)."""
        held = self.positions.get(sym)
        if not held or not self.closes.get(sym):
            return 0.0
        meta = self.meta[sym]
        qty, _cost = held
        price = self.closes[sym][-1]
        return qty * price * (10 ** self.quote_scale) / (10 ** (_int(meta.get("qty_scale")) + _int(meta.get("price_scale"))))

    def qty_for_value(self, sym, value_units):
        """Quantity (raw int units) worth roughly value_units at last close."""
        if not self.closes.get(sym) or self.closes[sym][-1] <= 0:
            return 0
        meta = self.meta[sym]
        price = self.closes[sym][-1]
        return int(value_units * (10 ** (_int(meta.get("qty_scale")) + _int(meta.get("price_scale"))))
                   / (price * (10 ** self.quote_scale)))

    # -- indicators ---------------------------------------------------------
    @staticmethod
    def _ret(closes, horizon):
        if len(closes) > horizon and closes[-1 - horizon] > 0:
            return math.log(closes[-1] / closes[-1 - horizon])
        if len(closes) >= 2 and closes[0] > 0:
            return math.log(closes[-1] / closes[0]) * min(1.0, horizon / max(1, len(closes) - 1)) ** 0.5
        return 0.0

    @staticmethod
    def _vol(closes, window=24):
        rets = []
        seg = closes[-(window + 1):]
        for a, b in zip(seg, seg[1:]):
            if a > 0 and b > 0:
                rets.append(math.log(b / a))
        if len(rets) < 3:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(0.001, math.sqrt(var))

    @staticmethod
    def _ema(closes, span):
        if not closes:
            return None
        k = 2.0 / (span + 1.0)
        ema = closes[0]
        for c in closes[1:]:
            ema += k * (c - ema)
        return ema

    def score(self, sym):
        closes = self.closes[sym]
        if len(closes) < 2:
            # Only the first bar: use its open->close move as the seed signal.
            if closes and self.opens[sym] and self.opens[sym][-1] > 0:
                return math.log(closes[-1] / self.opens[sym][-1])
            return 0.0
        mom = sum(w * self._ret(closes, h) for h, w in MOM_HORIZONS)
        return mom - VOL_PENALTY * self._vol(closes) * math.sqrt(6)

    def trend_ok(self, sym):
        closes = self.closes[sym]
        if len(closes) < 4:
            return True  # not enough history to veto; score ranking decides
        ema_slow = self._ema(closes, EMA_SLOW)
        mom6 = self._ret(closes, 6)
        return closes[-1] >= 0.995 * ema_slow and mom6 > -0.02

    def regime_exposure(self):
        """Target total invested fraction from the equal-weight index trend."""
        idx = []
        usable = [s for s in self.symbols if len(self.closes[s]) >= 2]
        if not usable:
            return 0.97
        n = min(len(self.closes[s]) for s in usable)
        for i in range(n):
            idx.append(sum(self.closes[s][-n + i] / self.closes[s][-n] for s in usable) / len(usable))
        if len(idx) < 4:
            return 0.97
        mom6 = math.log(idx[-1] / idx[-7]) if len(idx) > 6 else math.log(idx[-1] / idx[0])
        mom24 = math.log(idx[-1] / idx[-25]) if len(idx) > 24 else mom6
        ema = self._ema(idx, EMA_SLOW)
        above = idx[-1] >= ema
        if above and mom6 > 0:
            return 1.0
        if above or mom6 > 0:
            return 0.9
        if mom6 > -0.03 and mom24 > -0.06:
            return 0.6
        return 0.2

    # -- order helpers ------------------------------------------------------
    def _order(self, side, sym, amount_key, amount):
        self.order_seq += 1
        return {"side": side, "client_id": "o%d" % self.order_seq, "symbol": sym,
                amount_key: str(int(amount)), "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def risk_exits(self):
        """Hourly exits: hard stop, trailing stop, severe trend break."""
        orders = []
        for sym in sorted(self.positions):
            qty, cost = self.positions[sym]
            value = self.position_value(sym)
            closes = self.closes[sym]
            reason = False
            if cost > 0 and value > 0 and value / cost - 1.0 <= STOP_LOSS:
                reason = True
            peak = self.peak.get(sym)
            if peak and closes and closes[-1] / peak - 1.0 <= TRAIL_STOP:
                reason = True
            if len(closes) >= 8:
                ema_fast = self._ema(closes, EMA_FAST)
                if closes[-1] < 0.98 * ema_fast and self._ret(closes, 6) < -0.04:
                    reason = True
            if reason:
                orders.append(self._order("sell", sym, "qty", qty))
        return orders

    def target_weights(self):
        exposure = self.regime_exposure()
        ranked = sorted((s for s in self.symbols if self.closes[s]),
                        key=lambda s: (-self.score(s), s))
        rank = {s: i for i, s in enumerate(ranked)}
        chosen = [s for s in ranked if self.trend_ok(s)][:TOP_N]
        # Stickiness: keep a held asset that still ranks respectably instead
        # of paying two fees to swap it for a near-identical score.
        for sym in sorted(self.positions):
            if sym not in chosen and rank.get(sym, 99) < STICKY_RANK and self.trend_ok(sym):
                if len(chosen) < TOP_N:
                    chosen.append(sym)
                elif chosen and rank[sym] < rank[chosen[-1]] + 2:
                    chosen[-1] = sym
        if not chosen:
            chosen = ranked[:2]  # keep some skin in the game for min-trades
            exposure = min(exposure, 0.3)
        weights = {}
        if chosen:
            # Inverse-volatility weights, water-filled so the per-symbol cap
            # does not silently shrink total exposure below target (cash drag
            # is what loses a broad rally to buy-and-hold).
            inv = {s: 1.0 / self._vol(self.closes[s]) for s in chosen}
            remaining = exposure
            pool = dict(inv)
            while pool and remaining > 1e-9:
                total = sum(pool.values())
                capped = [s for s in pool if remaining * pool[s] / total >= self.max_weight]
                if not capped:
                    for s in pool:
                        weights[s] = remaining * pool[s] / total
                    break
                for s in capped:
                    weights[s] = self.max_weight
                    remaining -= self.max_weight
                    del pool[s]
        return weights

    def rebalance(self):
        """Sell what is overweight / unwanted now; queue buys for next bar."""
        weights = self.target_weights()
        equity = max(self.equity, 1)
        sells = []
        buys = []
        for sym in sorted(set(self.positions) | set(weights)):
            target_value = weights.get(sym, 0.0) * equity
            current_value = self.position_value(sym)
            diff = target_value - current_value
            if diff < -MIN_TRADE_FRAC * equity and sym in self.positions:
                qty, _cost = self.positions[sym]
                sell_qty = qty if target_value <= 0 else min(qty, self.qty_for_value(sym, -diff))
                if sell_qty > 0:
                    sells.append(self._order("sell", sym, "qty", sell_qty))
            elif diff > MIN_TRADE_FRAC * equity:
                buys.append((sym, int(diff)))
        if sells:
            self.pending_buys = buys
            return sells[:self.max_orders]
        return self._execute_buys(buys)

    def _execute_buys(self, buys):
        orders = []
        cash = self.cash
        held = len(self.positions)
        for sym, notional in buys:
            if len(orders) >= self.max_orders:
                break
            if sym not in self.positions and held >= self.max_positions:
                continue
            room = int(self.max_weight * self.equity - self.position_value(sym))
            amount = min(notional, cash, room)
            if amount < max(self.min_notional, 1):
                continue
            orders.append(self._order("buy", sym, "notional_quote_units", amount))
            cash -= amount
            if sym not in self.positions:
                held += 1
        return orders

    def decide(self):
        if self.seq < self.warmup_bars:
            return []
        if self.pending_buys is not None:
            buys, self.pending_buys = self.pending_buys, None
            orders = self._execute_buys(buys)
            if orders:
                return orders
        exits = self.risk_exits()
        if exits:
            return exits[:self.max_orders]
        if self.seq % REBALANCE_EVERY == 0:
            return self.rebalance()
        return []


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            seq = _int(msg.get("seq"), 0)
            orders = []
            if bot is not None:
                try:
                    bot.apply_batch(msg)
                    orders = bot.decide()
                except Exception:
                    orders = []  # never crash: an empty reply keeps us ranked
            out.write(json.dumps({"type": "reply", "seq": seq, "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
