# btc_news_signal.py
# FastAPI backend for BTC / Gold / Silver signals + flip-guard + planner + (optional) Telegram alerts

import os, math, time, asyncio
from datetime import datetime
from typing import Dict, Any, Optional

import aiohttp
from fastapi import FastAPI, Request, Query
from fastapi.responses import JSONResponse
from starlette.templating import Jinja2Templates

# ---------------- Templates ----------------
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ---------------- Env (Telegram optional) ----------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID")

# ---------------- Config ----------------
ASSET_META = {
    "BTCUSD": {"yf": "BTC-USD",   "display": "BTC / USD",   "interval": "1m"},
    "XAUUSD": {"yf": "XAUUSD=X",  "display": "GOLD / USD",  "interval": "5m"},
    "XAGUSD": {"yf": "XAGUSD=X",  "display": "SILVER / USD","interval": "5m"},
}

# Yahoo needs a real browser UA sometimes
YH_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
    )
}

LOCK_REQUIRED_SEC   = 45   # after a flip, keep side locked
PENDING_REQUIRED_SEC= 5    # require consistent new side for N sec before flip
EMA_FAST, EMA_SLOW  = 9, 21
ATR_LEN             = 14
TRAIL_MULT          = 1.2
TRAIL_MIN_USD       = {"BTCUSD": 50.0, "XAUUSD": 1.5, "XAGUSD": 0.05}
BUY_CONF, SELL_CONF = 60, 60   # thresholds for advisor

def fmt_time_local(dt: Optional[datetime]=None) -> str:
    dt = dt or datetime.now()
    try:   # Windows
        return dt.strftime("%#I:%M:%S %p")
    except ValueError:  # Mac/Linux
        return dt.strftime("%-I:%M:%S %p")

def clamp(x, a, b): return max(a, min(b, x))

def ema(series, length):
    if not series or len(series) < length: return None
    k = 2/(length+1); e = series[0]
    for v in series[1:]: e = v*k + e*(1-k)
    return e

def atr(highs, lows, closes, length=14):
    n = min(len(highs), len(lows), len(closes))
    if n < length+1: return None
    trs = []
    for i in range(1, n):
        trs.append(max(
            highs[i]-lows[i],
            abs(highs[i]-closes[i-1]),
            abs(lows[i]-closes[i-1])
        ))
    rma = trs[0]; alpha = 1/length
    for v in trs[1:]: rma = alpha*v + (1-alpha)*rma
    return rma

# ---------------- Global State ----------------
ASSETS: Dict[str, Dict[str, Any]] = {
    a: {
        "asset": a, "display": ASSET_META[a]["display"], "spot_price": 0.0,
        "updated_at": fmt_time_local(),
        "side": "DOWN", "confidence_pct": 50.0, "advice": "WAIT", "advice_reason": "",
        "position": "FLAT", "entry_price": None, "trailing_stop": None,
        "last_action": None, "last_action_price": None,
        "proj_up_price": None, "proj_dn_price": None, "proj_up_pct": None, "proj_dn_pct": None,
        "exp5_up_price": None, "exp5_dn_price": None, "exp5_up_pct": None, "exp5_dn_pct": None,
        "exp15_up_price": None, "exp15_dn_price": None, "exp15_up_pct": None, "exp15_dn_pct": None,
        "lock_required_sec": LOCK_REQUIRED_SEC, "lock_start_ts": None,
        "pending_side": None, "pending_start_ts": None, "pending_eta_sec": 0, "lock_elapsed_sec": 0,
        "scalp": {"advice":"WAIT","reason":"scalper idle","orb_high":None,"orb_low":None,"vwap":None,"session":""},
        "_highs": [], "_lows": [], "_closes": [], "_atr": 0.0
    } for a in ASSET_META.keys()
}
STATE_LOCK = asyncio.Lock()

# ---------------- Data fetch ----------------
async def fetch_coinbase_spot(session: aiohttp.ClientSession) -> Optional[float]:
    try:
        async with session.get("https://api.coinbase.com/v2/prices/spot?currency=USD", timeout=8) as r:
            if r.status==200:
                j = await r.json(); return float(j["data"]["amount"])
    except Exception: pass
    return None

async def fetch_binance_usdt(session: aiohttp.ClientSession, symbol="BTCUSDT") -> Optional[float]:
    try:
        async with session.get(f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}", timeout=8) as r:
            if r.status==200:
                j = await r.json(); return float(j["price"])
    except Exception: pass
    return None

async def fetch_yahoo_quote(session: aiohttp.ClientSession, yf_symbol: str) -> Optional[float]:
    try:
        async with session.get(
            f"https://query1.finance.yahoo.com/v7/finance/quote?symbols={yf_symbol}",
            headers=YH_HEADERS, timeout=8
        ) as r:
            if r.status==200:
                j = await r.json()
                res = j.get("quoteResponse",{}).get("result",[])
                if res:
                    p = res[0].get("regularMarketPrice") or res[0].get("bid") or res[0].get("ask")
                    return None if p is None else float(p)
    except Exception: pass
    return None

async def fetch_yahoo_bars(session: aiohttp.ClientSession, yf_symbol: str, interval: str, range_str: str) -> Optional[Dict[str,list]]:
    try:
        async with session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_symbol}?range={range_str}&interval={interval}&includeTimestamps=true&includePrePost=false",
            headers=YH_HEADERS, timeout=10
        ) as r:
            if r.status!=200: return None
            j = await r.json()
            res = (j.get("chart",{}) or {}).get("result",[])
            if not res: return None
            q = (((res[0].get("indicators",{}) or {}).get("quote",[]) or []))
            if not q: return None
            q = q[0]
            highs = [float(x) for x in (q.get("high")  or []) if x is not None]
            lows  = [float(x) for x in (q.get("low")   or []) if x is not None]
            clos  = [float(x) for x in (q.get("close") or []) if x is not None]
            if not highs or not lows or not clos: return None
            return {"highs":highs, "lows":lows, "closes":clos}
    except Exception: pass
    return None

# ---------------- Signal/Advisor ----------------
def compute_side_conf(highs,lows,closes):
    if len(closes)<max(EMA_SLOW+2, ATR_LEN+2): return "DOWN", 50.0, 0.0
    ef = ema(closes[-EMA_FAST-40:], EMA_FAST)
    es = ema(closes[-EMA_SLOW-40:], EMA_SLOW)
    a  = atr(highs,lows,closes, ATR_LEN) or 0.0
    if ef is None or es is None: return "DOWN", 50.0, a
    spread = ef-es
    side = "UP" if spread>=0 else "DOWN"
    norm = 0 if a<=0 else clamp(abs(spread)/(a*1.2), 0, 1)
    conf = 50 + norm*45
    return side, conf, a

def projections(price: float, atr_val: float) -> Dict[str, float]:
    if not price or not atr_val:
        return {k: None for k in [
            "proj_up_price","proj_dn_price","proj_up_pct","proj_dn_pct",
            "exp5_up_price","exp5_dn_price","exp5_up_pct","exp5_dn_pct",
            "exp15_up_price","exp15_dn_price","exp15_up_pct","exp15_dn_pct"
        ]}
    def pct(a,b): return ((a/b)-1.0)*100.0
    up = price + atr_val*0.5
    dn = price - atr_val*0.5
    sc5, sc15 = math.sqrt(5), math.sqrt(15)
    e5u  = price + atr_val*0.6*sc5
    e5d  = price - atr_val*0.6*sc5
    e15u = price + atr_val*0.6*sc15
    e15d = price - atr_val*0.6*sc15
    return {
        "proj_up_price": up,  "proj_dn_price": dn,
        "proj_up_pct": pct(up, price),   "proj_dn_pct": abs(pct(dn, price)),
        "exp5_up_price": e5u, "exp5_dn_price": e5d,
        "exp5_up_pct": pct(e5u, price),  "exp5_dn_pct": abs(pct(e5d, price)),
        "exp15_up_price": e15u, "exp15_dn_price": e15d,
        "exp15_up_pct": pct(e15u, price), "exp15_dn_pct": abs(pct(e15d, price)),
    }

def apply_flip_guard(st: Dict[str,Any], new_side: str) -> str:
    cur = st.get("side","DOWN"); ts = time.time()
    if st.get("lock_start_ts"):
        if (ts - st["lock_start_ts"]) < st.get("lock_required_sec", LOCK_REQUIRED_SEC):
            st["pending_side"] = None; st["pending_start_ts"] = None
            return cur
        else:
            st["lock_start_ts"] = None
    if new_side == cur:
        st["pending_side"]=None; st["pending_start_ts"]=None
        return cur
    if st.get("pending_side") != new_side:
        st["pending_side"] = new_side; st["pending_start_ts"] = ts
        return cur
    if (ts - (st.get("pending_start_ts") or ts)) >= PENDING_REQUIRED_SEC:
        st["side"] = new_side; st["lock_start_ts"]=ts
        st["pending_side"]=None; st["pending_start_ts"]=None
        return new_side
    return cur

def advice_engine(st: Dict[str,Any]) -> None:
    price = st.get("spot_price") or 0.0
    conf  = st.get("confidence_pct", 50.0)
    side  = st.get("side","DOWN")
    pos   = st.get("position","FLAT")
    atr_v = st.get("_atr") or 0.0

    # trailing stop (long-only)
    if pos=="LONG" and price and atr_v:
        gap = max(TRAIL_MULT*atr_v, TRAIL_MIN_USD.get(st["asset"],0.0))
        st["trailing_stop"] = max(st.get("trailing_stop") or (price-gap), price-gap)

    if pos=="FLAT":
        if side=="UP" and conf>=BUY_CONF:
            st["advice"]="BUY";  st["advice_reason"]=f"trend up & conf≥{BUY_CONF}"
        else:
            st["advice"]="WAIT"; st["advice_reason"]="no setup"
    else:
        hit_stop = (st["trailing_stop"] is not None) and (price <= st["trailing_stop"])
        down_conf = (side=="DOWN" and conf>=SELL_CONF)
        if hit_stop or down_conf:
            st["advice"]="SELL"; st["advice_reason"]="stop hit" if hit_stop else f"downside conf≥{SELL_CONF}"
        else:
            st["advice"]="HOLD"; st["advice_reason"]="holding long; trail active"

# ---------------- Updater workers ----------------
async def update_asset(session: aiohttp.ClientSession, asset: str):
    meta = ASSET_META[asset]; yf = meta["yf"]; interval = meta["interval"]
    price = None
    if asset=="BTCUSD":
        price = await fetch_coinbase_spot(session)
        if price is None:
            p2 = await fetch_binance_usdt(session, "BTCUSDT")
            price = float(p2) if p2 is not None else None
    if price is None:
        price = await fetch_yahoo_quote(session, yf)

    bars = await fetch_yahoo_bars(
        session, yf, interval,
        "2h" if interval=="1m" else "1d"
    )

    async with STATE_LOCK:
        st = ASSETS[asset]
        if price is None and bars and bars.get("closes"):
            price = float(bars["closes"][-1])
        if price is not None:
            st["spot_price"] = float(price)

        if bars:
            highs, lows, clos = bars["highs"][-200:], bars["lows"][-200:], bars["closes"][-200:]
            st["_highs"], st["_lows"], st["_closes"] = highs, lows, clos

            side, conf, a = compute_side_conf(highs,lows,clos)
            eff_side = apply_flip_guard(st, side)
            st["_atr"] = a or 0.0
            st["confidence_pct"] = round(conf,2)
            st["side"] = eff_side

            st.update(projections(st["spot_price"], st["_atr"]))

            ts = time.time()
            st["pending_eta_sec"] = max(0, int(PENDING_REQUIRED_SEC - (ts - (st.get("pending_start_ts") or ts)))) if st.get("pending_side") else 0
            st["lock_elapsed_sec"] = int(ts - st["lock_start_ts"]) if st.get("lock_start_ts") else 0

            advice_engine(st)
            st["updated_at"] = fmt_time_local()

async def worker_prices():
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                await asyncio.gather(
                    update_asset(session,"BTCUSD"),
                    update_asset(session,"XAUUSD"),
                    update_asset(session,"XAGUSD"),
                )
            except Exception: pass
            await asyncio.sleep(5)

# ---------------- Telegram ----------------
async def telegram_send(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID: return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode":"HTML", "disable_web_page_preview":True}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=10) as r:
                return r.status==200
    except Exception: return False

async def worker_telegram_notifier():
    last_adv = {}
    while True:
        try:
            if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
                for a,st in ASSETS.items():
                    adv = st.get("advice")
                    if adv is not None and last_adv.get(a) != adv:
                        if adv in ("BUY","SELL"):
                            msg=(f"⚡ <b>{a}</b> advisor: <b>{adv}</b>\n"
                                 f"Price: {st.get('spot_price',0):,.2f} USD\n"
                                 f"Conf: {st.get('confidence_pct',0):.0f}%\n"
                                 f"{st.get('advice_reason','')}")
                            await telegram_send(msg)
                        last_adv[a] = adv
        except Exception: pass
        await asyncio.sleep(1)

# ---------------- FastAPI ----------------
app = FastAPI()

@app.get("/")
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/signals/all")
async def signals_all():
    async with STATE_LOCK:
        regime = {"risk":"neutral","shock":False}
        return JSONResponse({k:{**v,"regime":regime} for k,v in ASSETS.items()})

@app.get("/signals/latest")
async def signals_latest(asset: str = Query(..., regex="^(BTCUSD|XAUUSD|XAGUSD)$")):
    async with STATE_LOCK:
        return JSONResponse(ASSETS[asset])

@app.post("/position/open")
async def position_open(asset: str = Query(..., regex="^(BTCUSD|XAUUSD|XAGUSD)$"), entry: Optional[float]=None):
    async with STATE_LOCK:
        st = ASSETS[asset]
        price = float(entry) if entry else (st.get("spot_price") or 0.0)
        st["position"]="LONG"; st["entry_price"]=price
        gap = max(TRAIL_MULT*(st.get("_atr") or 0.0), TRAIL_MIN_USD.get(asset,0.0))
        st["trailing_stop"]=price-gap
        st["last_action"]="BUY"; st["last_action_price"]=price
        st["advice"]="HOLD"; st["advice_reason"]="manual open"
    return {"ok":True}

@app.post("/position/flat")
async def position_flat(asset: str = Query(..., regex="^(BTCUSD|XAUUSD|XAGUSD)$")):
    async with STATE_LOCK:
        st = ASSETS[asset]
        st["position"]="FLAT"; st["entry_price"]=None; st["trailing_stop"]=None
        st["last_action"]="SELL"; st["last_action_price"]=st.get("spot_price")
        st["advice"]="WAIT"; st["advice_reason"]="manual exit"
    return {"ok":True}

@app.post("/planner")
async def planner(
    asset: str = Query(..., regex="^(BTCUSD|XAUUSD|XAGUSD)$"),
    equity: float = Query(..., gt=0),
    risk_pct: float = Query(..., gt=0),
    goal_usd: Optional[float] = Query(None),
    tp_move_pct: Optional[float] = Query(None),
    leverage_cap: Optional[float] = Query(None, gt=0),
):
    async with STATE_LOCK:
        st = ASSETS[asset]
        price = st.get("spot_price") or 0.0
        atr_v = st.get("_atr") or 0.0

    risk_budget = equity*(risk_pct/100.0)
    stop_dist = max(TRAIL_MULT*atr_v, TRAIL_MIN_USD.get(asset,0.0))
    stop_price = max(0.01, price - stop_dist)

    if tp_move_pct and tp_move_pct>0:
        tp_price = price*(1+tp_move_pct/100.0); used_pct=True
    else:
        tp_price = (st.get("exp5_up_price") or price + stop_dist*1.2); used_pct=False

    tp_move_eff = ((tp_price/price)-1.0)*100.0
    per_unit_risk = price - stop_price
    qty = 0.0 if per_unit_risk<=0 else (risk_budget/per_unit_risk)
    notional = qty*price
    lev = 0.0 if equity<=0 else (notional/equity)

    if leverage_cap and lev>leverage_cap:
        scale = leverage_cap/lev
        qty*=scale; notional*=scale; lev=leverage_cap

    loss_stop = (price - stop_price)*qty
    gain_tp   = max(0.0, (tp_price - price)*qty)
    rr = 0.0 if loss_stop==0 else (gain_tp/loss_stop)

    meets = True; req_tp_price=None; req_tp_move=None
    if goal_usd and goal_usd>0 and (gain_tp+1e-9 < goal_usd):
        meets=False
        need = price + (goal_usd/max(qty,1e-9))
        req_tp_price=need; req_tp_move=((need/price)-1.0)*100.0

    return {
        "ok": True, "asset":asset, "side":"LONG",
        "entry":price, "stop":stop_price, "tp":tp_price,
        "tp_move_pct":tp_move_eff, "qty_units":qty, "notional_usd":notional,
        "est_leverage_x":lev, "risk_budget_usd":risk_budget,
        "loss_at_stop_usd":loss_stop, "gain_at_tp_usd":gain_tp, "risk_reward":rr,
        "notes": f"ATR={atr_v:.2f}, trail floor={TRAIL_MIN_USD.get(asset,0.0)}",
        "meets_profit_goal":meets, "profit_goal_usd":goal_usd,
        "required_tp_price_for_goal":req_tp_price, "required_tp_move_pct_for_goal":req_tp_move,
        "used_tp_move_pct_input":used_pct,
    }

@app.post("/telegram/test")
async def telegram_test():
    ok = await telegram_send("✅ Telegram connected! You'll get BUY/SELL alerts from advisor.")
    return {"ok": bool(ok)}

# ---------------- Startup ----------------
@app.on_event("startup")
async def _startup():
    asyncio.create_task(worker_prices())
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        asyncio.create_task(worker_telegram_notifier())
