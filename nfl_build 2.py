"""Daily NFL build: download stats and injuries, refit the model, add FanDuel lines, write site/index.html."""
import os, json, re, math, unicodedata, datetime as dt
from collections import defaultdict
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests

ET = ZoneInfo('America/New_York'); NOW = dt.datetime.now(ET); TODAY = NOW.date()
SEASON = TODAY.year if TODAY.month >= 8 else TODAY.year - 1
BASE = 'https://github.com/nflverse/nflverse-data/releases/download/'
# stat: (box score column, opportunity column, minimum recent opportunities to be listed)
STATS = {'pass':('passing_yards','attempts',15), 'passtd':('passing_tds','attempts',15), 'cmp':('completions','attempts',15),
         'att':('attempts','attempts',15), 'int':('passing_interceptions','attempts',15), 'rush':('rushing_yards','carries',2),
         'car':('carries','carries',2), 'recyd':('receiving_yards','targets',1.5), 'rec':('receptions','targets',1.5),
         'anytd':('tds','touches',2)}
ELIG = {'pass':['QB'], 'passtd':['QB'], 'cmp':['QB'], 'att':['QB'], 'int':['QB'], 'rush':['QB','RB','WR'], 'car':['QB','RB','WR'],
        'recyd':['RB','WR','TE'], 'rec':['RB','WR','TE'], 'anytd':['QB','RB','WR','TE']}
POISSON = ('passtd','int','anytd')      # low counts
BASECOLS = ['attempts','completions','passing_yards','passing_tds','passing_interceptions','carries','rushing_yards','rushing_tds',
            'targets','receptions','receiving_yards','receiving_tds']
NAMES = {'ARI':'Arizona Cardinals','ATL':'Atlanta Falcons','BAL':'Baltimore Ravens','BUF':'Buffalo Bills','CAR':'Carolina Panthers',
 'CHI':'Chicago Bears','CIN':'Cincinnati Bengals','CLE':'Cleveland Browns','DAL':'Dallas Cowboys','DEN':'Denver Broncos','DET':'Detroit Lions',
 'GB':'Green Bay Packers','HOU':'Houston Texans','IND':'Indianapolis Colts','JAX':'Jacksonville Jaguars','KC':'Kansas City Chiefs',
 'LA':'Los Angeles Rams','LAC':'Los Angeles Chargers','LV':'Las Vegas Raiders','MIA':'Miami Dolphins','MIN':'Minnesota Vikings',
 'NE':'New England Patriots','NO':'New Orleans Saints','NYG':'New York Giants','NYJ':'New York Jets','PHI':'Philadelphia Eagles',
 'PIT':'Pittsburgh Steelers','SEA':'Seattle Seahawks','SF':'San Francisco 49ers','TB':'Tampa Bay Buccaneers','TEN':'Tennessee Titans','WAS':'Washington Commanders'}

def fetch(path, name):
    if not os.path.exists(name):
        r = requests.get(BASE+path, timeout=120); r.raise_for_status(); open(name,'wb').write(r.content)
    return pd.read_csv(name, low_memory=False) if name.endswith('.csv') else pd.read_parquet(name)

games = fetch('schedules/games.csv', 'games.csv')
stats = pd.concat([fetch(f'stats_player/stats_player_week_{y}.parquet', f'stats_player_week_{y}.parquet') for y in range(SEASON-3, SEASON+1)])
stats = stats[stats.position.isin(['QB','RB','FB','WR','TE'])].copy()
for c in BASECOLS: stats[c] = stats[c].fillna(0)
stats['tds'] = stats.rushing_tds + stats.receiving_tds
stats['touches'] = stats.carries + stats.targets
games = games[games.season >= SEASON-3].sort_values(['gameday','gametime'])
bygame = {k: v for k, v in stats.groupby(['game_id','team'])}

class Player:
    def __init__(s): s.h = []; s.team = None; s.last = -99; s.season = None
P = defaultdict(Player)
teamgames = defaultdict(int)
allowed = defaultdict(list)     # (defense, stat, position) -> yards allowed per game
league = defaultdict(list)
def pos(p): return 'RB' if p == 'FB' else p
def ewma(v, a): 
    w = (1-a)**np.arange(len(v))[::-1]; return float(np.dot(w, v)/w.sum())

def features(q, stat, team, opp, home, spread, total, rest, vac, wx, own, them, qbchg):
    col, opc, _ = STATS[stat]
    y = [h[col] for h in q.h[-20:]]; o = [h[opc] for h in q.h[-20:]]
    cur = [h[col] for h in q.h if h['season'] == q.season]
    d = allowed[(opp, stat, q.pos)][-8:]; lg = league[(stat, q.pos)][-200:]
    lgm = np.mean(lg) if lg else 1.0
    matchup = (sum(d)+lgm*4)/((len(d)+4)*lgm) if lgm else 1.0
    base = ewma(y, .15); opp_recent = ewma(o, .35); eff = sum(y)/max(sum(o), 1)
    implied = total/2 + (spread if home else -spread)/2
    return [1.0, base, ewma(y, .4), float(np.mean(cur)) if cur else base, opp_recent*eff, opp_recent,
            base*(matchup-1), base*(implied-22)/22, base*(spread if home else -spread)/10, float(home),
            base*wx['wind']/10, base*wx['rain'], base*wx['snow'], base*(rest-7)/7, base*vac, opp_recent*vac,
            base*own['ol'], base*them['dl'], base*them['lb'], base*them['db'], base*qbchg]

def eligible(q, stat):
    if len(q.h) < 3: return False
    return q.pos in ELIG[stat] and ewma([h[STATS[stat][1]] for h in q.h[-6:]], .35) >= STATS[stat][2]

def vacated(team, stat, season, missing):
    """Share of the team's recent targets or carries belonging to players who are missing."""
    opc = STATS[stat][1]
    if opc == 'attempts': return 0.0
    mine = {i: ewma([h[opc] for h in q.h[-6:]], .35) for i, q in P.items()
            if q.team == team and q.season == season and teamgames[team]-q.last <= 3}   # recent, same season only
    tot = sum(mine.values())
    return sum(v for i, v in mine.items() if i in missing)/tot if tot else 0.0

def context(g, team):
    home = team == g.home_team
    return dict(opp=g.away_team if home else g.home_team, home=home,
        spread=0.0 if pd.isna(g.spread_line) else float(g.spread_line),
        total=44.0 if pd.isna(g.total_line) else float(g.total_line),
        rest=float(g.home_rest if home else g.away_rest))

def norm(n):
    n = unicodedata.normalize('NFKD', str(n)).encode('ascii','ignore').decode().lower()
    return re.sub(r'\b(jr|sr|ii|iii|iv|v)\b|[^a-z]', '', n)

# game-day weather as recorded in the play-by-play, outdoor games only
weather = {}
for y in range(SEASON-3, SEASON+1):
    fetch(f'pbp/play_by_play_{y}.parquet', f'play_by_play_{y}.parquet')
    w = pd.read_parquet(f'play_by_play_{y}.parquet', columns=['game_id','weather','roof','wind']).drop_duplicates('game_id')
    for r in w[w.roof.isin(['outdoors','open'])].itertuples():
        t = str(r.weather or '').lower(); sky = t.split('temp:')[0]
        m = re.search(r'wind:[^,]*?(\d+)\s*mph', t)
        weather[r.game_id] = {'wind': float(m.group(1)) if m else (0.0 if pd.isna(r.wind) else float(r.wind)),
            'rain': float(bool(re.search(r'rain|shower|drizzle', sky)) and not re.search(r'chance|possible|expected', sky)),
            'snow': float(bool(re.search(r'snow|flurr', sky)) and not re.search(r'chance|possible|expected', sky))}
CALM = {'wind': 0.0, 'rain': 0.0, 'snow': 0.0}

GROUPS = {'T':'ol','G':'ol','C':'ol','OL':'ol','DE':'dl','DT':'dl','NT':'dl','DL':'dl','LB':'lb','ILB':'lb','OLB':'lb','MLB':'lb','CB':'db','S':'db','SS':'db','FS':'db','DB':'db','SAF':'db'}
snaps = pd.concat([fetch(f'snap_counts/snap_counts_{y}.parquet', f'snap_counts_{y}.parquet') for y in range(SEASON-3, SEASON+1)])
snapgame = {k: v for k, v in snaps.groupby(['game_id','team'])}
line = defaultdict(dict)        # team -> player -> recent snap shares (linemen and defenders)
snapn = defaultdict(int)

def recent_players(team, season):
    return {i: p for i, p in line[team].items() if p['season'] == season and snapn[team]-p['last'] <= 3}

def missing_share(team, season, absent):
    out = {'ol':0.0, 'dl':0.0, 'lb':0.0, 'db':0.0}
    for i, p in recent_players(team, season).items():
        if i in absent: out[p['group']] += float(np.mean(p['pct'][-6:]))
    return out

def add_snaps(game_id, team, season):
    df = snapgame.get((game_id, team))
    if df is None: return
    snapn[team] += 1
    for r in df.itertuples():
        grp = GROUPS.get(r.position)
        if not grp: continue
        pct = r.offense_pct if grp == 'ol' else r.defense_pct
        if not pct > 0: continue
        p = line[team].get(r.pfr_player_id)
        if p is None or p['season'] != season: p = line[team][r.pfr_player_id] = {'pct':[], 'season':season, 'group':grp, 'name':r.player}
        p['pct'].append(float(pct)); p['last'] = snapn[team]

def here_snaps(game_id, team):
    df = snapgame.get((game_id, team))
    return set() if df is None else set(df[(df.offense_snaps + df.defense_snaps) > 0].pfr_player_id)

# team ratings: points scored above and points prevented below an average team
LG = 22.5
off = defaultdict(float); dfs = defaultdict(float); rated = {}
qbstarts = defaultdict(list)
def qb_changed(team, season, qb):
    past = [q for y, q in qbstarts[team] if y == season]
    if not past or not isinstance(qb, str): return 0.0
    return float(qb != max(set(past), key=past.count))

def rating_update(g):
    for t in (g.home_team, g.away_team):
        if rated.get(t) not in (None, g.season): off[t] *= .6; dfs[t] *= .6
        rated[t] = g.season
    h, a = g.home_team, g.away_team
    edge = 0 if g.location == 'Neutral' else 1.0
    eh = g.home_score - (LG + off[h] - dfs[a] + edge); ea = g.away_score - (LG + off[a] - dfs[h] - edge)
    off[h] += .08*eh; dfs[a] -= .08*eh; off[a] += .08*ea; dfs[h] -= .08*ea

allgames = fetch('schedules/games.csv', 'games.csv')
for g in allgames[(allgames.season >= SEASON-6) & (allgames.season < SEASON-3) & allgames.result.notna()].sort_values(['gameday','gametime']).itertuples():
    rating_update(g)

def game_features(g, hm, am, wx, hqb, aqb):
    """hm and am are the home and away teams' missing snap shares and pass-catcher shares."""
    h, a = g.home_team, g.away_team
    for t in (h, a):
        if rated.get(t) not in (None, g.season): off[t] *= .6; dfs[t] *= .6; rated[t] = g.season
    eh = LG + off[h] - dfs[a]; ea = LG + off[a] - dfs[h]
    home = 0.0 if g.location == 'Neutral' else 1.0
    inj = lambda m: [m['ol'], m['dl'], m['lb'], m['db'], m['skill']]
    qh, qa = qb_changed(h, g.season, hqb), qb_changed(a, g.season, aqb)
    margin = [1.0, eh-ea, home, float(g.home_rest-g.away_rest), qh-qa] + [x-y for x, y in zip(inj(hm), inj(am))]
    total = [1.0, eh+ea-2*LG, wx['wind']/10, wx['rain'], wx['snow'], qh+qa] + [x+y for x, y in zip(inj(hm), inj(am))]
    return margin, total
game_rows = []

rows = {s: [] for s in STATS}
for g in games[games.result.notna()].itertuples():
    sides = {t: bygame.get((g.game_id, t)) for t in (g.home_team, g.away_team)}
    if any(v is None for v in sides.values()): continue
    wx = weather.get(g.game_id, CALM)
    miss = {}
    for team, df in sides.items():
        gone = set(recent_players(team, g.season)) - here_snaps(g.game_id, team)
        miss[team] = missing_share(team, g.season, gone)
        absent = {i for i, q in P.items() if q.team == team and i not in set(df.player_id)}
        miss[team]['skill'] = vacated(team, 'recyd', g.season, absent)
    gm, gt = game_features(g, miss[g.home_team], miss[g.away_team], wx, g.home_qb_id, g.away_qb_id)
    game_rows.append((g.season, gm, gt, g.home_score-g.away_score, g.home_score+g.away_score, g.spread_line, g.total_line))
    for team, df in sides.items():     # features use only earlier games
        c = context(g, team); here = set(df.player_id)
        absent = {i for i, q in P.items() if q.team == team and i not in here}
        vac = {s: vacated(team, s, g.season, absent) for s in STATS}
        qbchg = qb_changed(team, g.season, g.home_qb_id if c['home'] else g.away_qb_id)
        for r in df.itertuples():
            q = P.get(r.player_id)
            if q is None or q.season is None: continue
            for s in STATS:
                if eligible(q, s):
                    x = features(q, s, team, vac=vac[s], wx=wx, own=miss[team], them=miss[c['opp']], qbchg=qbchg if q.pos != 'QB' else 0.0, **c)
                    y = [h[STATS[s][0]] for h in q.h]
                    cur = [h[STATS[s][0]] for h in q.h if h['season'] == g.season]
                    rows[s].append((g.season, x, getattr(r, STATS[s][0]), np.mean(cur) if cur else x[1], np.mean(y[-4:])))
    for team, df in sides.items():     # then update history
        opp = g.away_team if team == g.home_team else g.home_team
        teamgames[team] += 1
        tot = defaultdict(float)
        for r in df.itertuples():
            q = P[r.player_id]; q.team = team; q.pos = pos(r.position); q.name = r.player_display_name; q.season = g.season; q.last = teamgames[team]
            h = {c: getattr(r, c) for c in BASECOLS + ['tds','touches']}
            h.update(season=g.season, label=f'Wk {g.week}', opp=opp); q.h.append(h)
            for s, (col, opc, _) in STATS.items():
                tot[(s, q.pos)] += h[col]
        for s in STATS:
            for p in ['QB','RB','WR','TE']:
                allowed[(opp, s, p)].append(tot[(s, p)]); league[(s, p)].append(tot[(s, p)])
    rating_update(g)
    for team in sides:
        add_snaps(g.game_id, team, g.season)
        qb = g.home_qb_id if team == g.home_team else g.away_qb_id
        if isinstance(qb, str): qbstarts[team].append((g.season, qb))

# ---------- fit ----------
model, spread_q, bt = {}, {}, {}
for s in STATS:
    tr = [r for r in rows[s] if r[0] < SEASON]; te = [r for r in rows[s] if r[0] == SEASON]
    X = np.array([r[1] for r in tr]); y = np.array([r[2] for r in tr], float)
    pen = np.eye(X.shape[1])*20; pen[0,0] = 0
    b = np.linalg.solve(X.T@X + pen, X.T@y); model[s] = b
    c = 10.0 if s in ('pass','rush','recyd') else 1.0
    mu = np.maximum(X@b, .01 if s in ('passtd','int','anytd') else .5); z = (y-mu)/np.sqrt(mu+c)
    spread_q[s] = {'c': c, 'q': [round(float(v),3) for v in np.quantile(z, np.linspace(.005,.995,199))]}
    if te:
        yt = np.array([r[2] for r in te], float); m = np.maximum(np.array([r[1] for r in te])@b, .01 if s in ('passtd','int','anytd') else .5)
        bt[s] = [len(te)] + [round(float(np.mean(np.abs(yt-v))),2) for v in (m, np.array([r[3] for r in te]), np.array([r[4] for r in te]))]

def prob_over(mu, s, line):
    m = max(mu, .01 if s in POISSON else .5)
    if s in POISSON:
        return 1 - sum(math.exp(-m)*m**k/math.factorial(k) for k in range(int(math.floor(line))+1))
    sd = math.sqrt(m + spread_q[s]['c'])
    return sum(round(m+z*sd) > line for z in spread_q[s]['q'])/len(spread_q[s]['q'])
record_rows = {}
for s in STATS:
    bins = [[0,0],[0,0],[0,0]]      # 50-60, 60-70, 70+ : [hits, calls]
    for r in rows[s]:
        if r[0] != SEASON: continue
        line_ = .5 if s == 'anytd' else math.floor(r[3]) + .5
        p = prob_over(float(np.dot(r[1], model[s])), s, line_); side = p >= .5; conf = p if side else 1-p
        k = 2 if conf >= .7 else 1 if conf >= .6 else 0
        bins[k][1] += 1; bins[k][0] += int((r[2] > line_) == side)
    record_rows[s] = bins

# ---------- game model: margin and total, deliberately blind to the betting line ----------
def ridge(X, y, lam):
    pen = np.eye(X.shape[1])*lam; pen[0,0] = 0
    return np.linalg.solve(X.T@X + pen, X.T@y)
gtr = [r for r in game_rows if r[0] < SEASON]; gte = [r for r in game_rows if r[0] == SEASON]
bm = ridge(np.array([r[1] for r in gtr]), np.array([r[3] for r in gtr], float), 15)
btot = ridge(np.array([r[2] for r in gtr]), np.array([r[4] for r in gtr], float), 15)
sdm = float(np.std([r[3]-np.dot(r[1], bm) for r in gtr]))
sdt = float(np.std([r[4]-np.dot(r[2], btot) for r in gtr]))
def record(rs, k_x, b, k_act, k_line):
    w = l = 0
    for r in rs:
        pred = float(np.dot(r[k_x], b)); ln = r[k_line]
        if pd.isna(ln) or r[k_act] == ln or abs(pred-ln) < 2: continue
        if (pred > ln) == (r[k_act] > ln): w += 1
        else: l += 1
    return [w, l]
gbt = {'n': len(gte), 'spread': record(gte, 1, bm, 3, 5), 'total': record(gte, 2, btot, 4, 6)}
if gte:
    gbt['err'] = [round(float(np.mean([abs(r[3]-np.dot(r[1], bm)) for r in gte])),1), round(float(np.mean([abs(r[3]-r[5]) for r in gte])),1),
                  round(float(np.mean([abs(r[4]-np.dot(r[2], btot)) for r in gte])),1), round(float(np.mean([abs(r[4]-r[6]) for r in gte])),1)]

# stadium coordinates for the forecast
STADIUMS = {'ATL97':(33.755,-84.401),'BAL00':(39.278,-76.623),'BOS00':(42.091,-71.264),'BUF00':(42.774,-78.787),'CAR00':(35.226,-80.853),
 'CHI98':(41.862,-87.617),'CIN00':(39.095,-84.516),'CLE00':(41.506,-81.699),'DAL00':(32.748,-97.093),'DEN00':(39.744,-105.020),
 'DET00':(42.340,-83.046),'GNB00':(44.501,-88.062),'HOU00':(29.685,-95.411),'IND00':(39.760,-86.164),'JAX00':(30.324,-81.637),
 'KAN00':(39.049,-94.484),'LAX01':(33.953,-118.339),'MIA00':(25.958,-80.239),'MIN01':(44.974,-93.258),'NAS00':(36.166,-86.771),
 'NOR00':(29.951,-90.081),'NYC01':(40.813,-74.074),'PHI00':(39.901,-75.168),'PHO00':(33.528,-112.263),'PIT00':(40.447,-80.016),
 'SEA00':(47.595,-122.332),'SFO01':(37.403,-121.970),'TAM00':(27.976,-82.503),'VEG00':(36.091,-115.184),'WAS00':(38.908,-76.864)}

def forecast(g, start):
    """Returns (weather for the model, description). Uses the three hours after kickoff."""
    if g.roof in ('dome','closed'): return CALM, 'Indoors: no weather effect.'
    if g.stadium_id not in STADIUMS: return CALM, 'No forecast for this stadium; assumed calm and dry.'
    lat, lon = STADIUMS[g.stadium_id]
    try:
        r = requests.get('https://api.open-meteo.com/v1/forecast', timeout=30, params={'latitude':lat, 'longitude':lon,
            'hourly':'temperature_2m,rain,showers,snowfall,wind_speed_10m', 'wind_speed_unit':'mph', 'temperature_unit':'fahrenheit',
            'timezone':'America/New_York', 'forecast_days':16})
        r.raise_for_status(); h = r.json()['hourly']
        first = h['time'].index(start.strftime('%Y-%m-%dT%H:00'))
        take = lambda k: [v for v in h[k][first:first+4] if v is not None]
        wind = float(np.mean(take('wind_speed_10m'))); rain = sum(take('rain'))+sum(take('showers')); snow = sum(take('snowfall'))
        wx = {'wind': wind, 'rain': float(rain >= 1.0), 'snow': float(snow >= 0.3)}
        sky = ' and '.join(n for n, on in (('rain', wx['rain']), ('snow', wx['snow'])) if on) or 'dry'
        hours.clear()
        for k in range(first, min(first+4, len(h['time']))):
            val = lambda n: h[n][k] or 0
            hours.append([h['time'][k][11:16], round(val('temperature_2m')), round(val('wind_speed_10m')), round(val('rain')+val('showers'),2), round(val('snowfall'),2)])
        return wx, f"Forecast: {np.mean(take('temperature_2m')):.0f}°F, wind {wind:.0f} mph, {sky}."
    except Exception as e:
        print('WARNING: forecast failed:', e); return CALM, 'Forecast unavailable; assumed calm and dry.'

# ---------- upcoming games and injuries ----------
up = games[(games.season == SEASON) & games.result.isna()]
up = up[up.gameday.map(lambda d: 0 <= (dt.date.fromisoformat(d)-TODAY).days <= 8)]
status, inj_weeks = {}, set(); inj = None
try:
    inj = fetch(f'injuries/injuries_{SEASON}.parquet', f'injuries_{SEASON}.parquet')
    for r in inj.itertuples():
        inj_weeks.add(int(r.week))
        if isinstance(r.report_status, str): status[(int(r.week), r.gsis_id)] = r.report_status
except Exception as e: print('WARNING: injury report failed:', e)
roster = {}; pfr2gsis = {}; people = {}
try:
    ro = fetch(f'rosters/roster_{SEASON}.parquet', f'roster_{SEASON}.parquet')
    roster = {r.gsis_id: (r.team, r.status) for r in ro.itertuples() if isinstance(r.gsis_id, str)}
    pfr2gsis = {r.pfr_id: r.gsis_id for r in ro.itertuples() if isinstance(r.pfr_id, str) and isinstance(r.gsis_id, str)}
    people = {r.gsis_id: (r.full_name, r.position) for r in ro.itertuples() if isinstance(r.gsis_id, str)}
except Exception as e: print('WARNING: roster failed:', e)

# Game statuses are only posted late in the week, so also use practice reports, last week's status and ESPN's live list.
OUT, FLAG = ('Out','Doubtful'), ('Questionable','Did not practice','Day-To-Day')
espn = {}
try:
    r = requests.get('https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries', timeout=30); r.raise_for_status()
    codes = {v: k for k, v in NAMES.items()}
    for t in r.json()['injuries']:
        for x in t.get('injuries', []):
            espn[(codes.get(t.get('displayName')), x['athlete']['displayName'])] = x.get('status', '')
    print('ESPN injury entries:', len(espn))
except Exception as e: print('WARNING: ESPN injury feed failed:', e)

def apply_injuries(week, team):
    ids = {i for i, (t, _) in roster.items() if t == team}
    if inj is not None:
        now = inj[(inj.week == week) & (inj.team == team)]
        last = inj[(inj.week == week-1) & (inj.team == team)]
        was_out = set(last[last.report_status.isin(OUT)].gsis_id)
        if not now.report_status.notna().any():     # final statuses not posted yet
            for r in now.itertuples():
                rest = 'not injury related' in str(r.practice_primary_injury).lower()
                if str(r.practice_status).startswith('Did Not') and not rest:
                    status[(week, r.gsis_id)] = 'Out' if r.gsis_id in was_out else 'Did not practice'
            for gid in was_out - set(now.gsis_id):
                status.setdefault((week, gid), 'Questionable')
    byname = {norm(people[i][0]): i for i in ids if i in people}
    for (t, name), st in espn.items():
        gid = byname.get(norm(name)) if t == team else None
        if not gid: continue
        low = st.lower()
        if low.startswith(('out','doubtful','injured reserve','suspen')): status[(week, gid)] = 'Out'
        elif low.startswith(('questionable','day')): status[(week, gid)] = 'Questionable'

out_games, noreport = [], False
hours = []
for g in up.itertuples():
    week = int(g.week)
    if week not in inj_weeks: noreport = True
    players = []
    start = dt.datetime.fromisoformat(f'{g.gameday}T{g.gametime}').replace(tzinfo=ET)
    hours.clear(); wx, wxtext = forecast(g, start); game_hours = list(hours)
    GONE = ('RES','CUT','DEV','SUS','PUP','NFI','RET','EXE')
    miss, report = {}, {}
    for team in (g.home_team, g.away_team):
        apply_injuries(week, team)
        byname = {norm(r.full_name): r.gsis_id for r in ro.itertuples() if r.team == team} if roster else {}
        absent = set()
        for i, p in recent_players(team, SEASON).items():
            gid = pfr2gsis.get(i) or byname.get(norm(p['name']))
            if status.get((week, gid)) in ('Out','Doubtful') or roster.get(gid, ('', 'ACT'))[1] in GONE: absent.add(i)
        miss[team] = missing_share(team, SEASON, absent)
        gone = {i for i, q in P.items() if q.season == SEASON and roster.get(i, (q.team,))[0] == team
                and (status.get((week, i)) in ('Out','Doubtful') or roster.get(i, ('', 'ACT'))[1] in GONE)}
        miss[team]['skill'] = vacated(team, 'recyd', SEASON, gone)
        report[team] = sorted(f"{people[i][0]} ({people[i][1]}, {st})" for (w, i), st in status.items()
                              if w == week and i in people and roster[i][0] == team)
        have = {norm(x.split(' (')[0]) for x in report[team]}
        report[team] += [f"{p['name']} ({p['group'].upper()}, not active)" for i, p in recent_players(team, SEASON).items() if i in absent and norm(p['name']) not in have]
    hq = g.home_qb_id if isinstance(g.home_qb_id, str) else None; aq = g.away_qb_id if isinstance(g.away_qb_id, str) else None
    for team in (g.away_team, g.home_team):
        c = context(g, team)
        mine = [(i, q) for i, q in P.items() if q.season == SEASON and roster.get(i, (q.team,))[0] == team]
        out = {i for i, q in mine if status.get((week, i)) in ('Out','Doubtful') or roster.get(i, ('', 'ACT'))[1] in ('RES','CUT','DEV','SUS','PUP','NFI','RET','EXE')}
        vac = {s: vacated(team, s, SEASON, out) for s in STATS}
        # one quarterback per team: the schedule's listed starter, else the healthy one with the most attempts this season
        qbs = {i: sum(h['attempts'] for h in q.h if h['season'] == SEASON) for i, q in mine if q.pos == 'QB' and i not in out}
        listed = g.home_qb_id if team == g.home_team else g.away_qb_id
        starter = listed if listed in qbs else max(qbs, key=qbs.get, default=None)
        for i, q in mine:
            if i in out or (q.pos == 'QB' and i != starter) or (i != starter and teamgames[team]-q.last > 3): continue
            qbchg = qb_changed(team, SEASON, starter) if q.pos != 'QB' else 0.0
            proj, wxfx, logs, vs = {}, {}, {}, {}
            for s in STATS:
                if not eligible(q, s): continue
                run = lambda w: float(max(model[s]@np.array(features(q, s, team, vac=vac[s], wx=w, own=miss[team], them=miss[c['opp']], qbchg=qbchg, **c)), 0))
                v = run(wx); dp = 2 if s in POISSON else 1
                proj[s] = round(v, dp); wxfx[s] = round(v - run(CALM), dp)
                col = STATS[s][0]
                logs[s] = [[f"{h['season']%100} {h['label']}", h['opp'], int(h[col])] for h in q.h[-10:]]
                vs[s] = [[f"{h['season']} {h['label']}", int(h[col])] for h in q.h if h['opp'] == c['opp']][-6:]
            if not proj: continue
            players.append({'id': i, 'name': q.name, 'team': team, 'pos': q.pos, 'q': status.get((week, i)) in FLAG, 'proj': proj, 'wx': wxfx, 'log': logs, 'vs': vs})
        players.sort(key=lambda p: (p['team'] != team, -sum(p['proj'].get(k, 0) for k in ('pass','rush','recyd'))))
    outs = [f"{q.name} ({t})" for t in (g.away_team, g.home_team) for i, q in P.items()
            if q.season == SEASON and roster.get(i, (q.team,))[0] == t and status.get((week, i)) in ('Out','Doubtful')]
    gm, gt = game_features(g, miss[g.home_team], miss[g.away_team], wx, hq, aq)
    pm, pt = float(np.dot(gm, bm)), float(np.dot(gt, btot))
    num = lambda v, d: d if pd.isna(v) else float(v)
    market = {'spread': num(g.spread_line, None), 'total': num(g.total_line, None),
              'homeSpreadOdds': num(g.home_spread_odds, -110), 'awaySpreadOdds': num(g.away_spread_odds, -110),
              'overOdds': num(g.over_odds, -110), 'underOdds': num(g.under_odds, -110),
              'homeML': num(g.home_moneyline, None), 'awayML': num(g.away_moneyline, None)}
    out_games.append({'id': g.game_id, 'a': g.away_team, 'h': g.home_team, 'week': week, 'date': g.gameday, 'start': start.isoformat(),
                      'players': players, 'outs': outs, 'weather': wxtext, 'hours': game_hours, 'report': report, 'margin': round(pm,1), 'points': round(pt,1), 'market': market, 'spread': context(g, g.home_team)['spread'], 'total': context(g, g.home_team)['total']})

# ---------- FanDuel lines from SportsGameOdds (fetched once per game, on game day) ----------
# The free plan counts one object per game returned, so we only ask when today has a game without saved lines.
STAT_IDS = {'passing_yards':'pass', 'rushing_yards':'rush', 'receiving_yards':'recyd', 'receiving_receptions':'rec',
            'passing_touchdowns':'passtd', 'passing_completions':'cmp', 'passing_attempts':'att', 'passing_interceptions':'int',
            'rushing_attempts':'car', 'touchdowns':'anytd'}
try: cache = json.load(open('lines.json'))
except Exception: cache = {}
ids = {g['id'] for g in out_games}
cache = {k: v for k, v in cache.items() if k in ids}
key, note = os.environ.get('SGO_API_KEY'), 'Picks appear on game days, once FanDuel has posted player lines.'
due = [g for g in out_games if g['date'] == str(TODAY) and g['id'] not in cache and dt.datetime.fromisoformat(g['start']) > NOW]
if not key: note = 'Add your SGO_API_KEY secret to turn on picks.'
elif due:
    try:
        params = {'leagueID':'NFL', 'bookmakerID':'fanduel', 'oddsAvailable':'true', 'limit':20,
                  'startsAfter': NOW.astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  'startsBefore': NOW.replace(hour=23, minute=59, second=59).astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
        r = requests.get('https://api.sportsgameodds.com/v2/events', params=params, headers={'x-api-key': key}, timeout=60); r.raise_for_status()
        events = r.json()['data']
        print('events returned:', len(events))
        for ev in events:
            teams = ev['teams']
            g = next((g for g in due if NAMES[g['h']] == teams['home']['names']['long'] and NAMES[g['a']] == teams['away']['names']['long']), None)
            if not g: continue
            fd = {}
            for o in (ev.get('odds') or {}).values():
                book = (o.get('byBookmaker') or {}).get('fanduel') or {}
                if o.get('statID') != 'points' or o.get('periodID') != 'game' or not book.get('available') or book.get('odds') is None: continue
                kind, side, who, price = o.get('betTypeID'), o.get('sideID'), o.get('statEntityID'), int(book['odds'])
                if kind == 'sp' and book.get('spread') is not None and side in ('home','away'):
                    fd[side+'SpreadOdds'] = price
                    if side == 'home': fd['spread'] = -float(book['spread'])     # positive means home favored
                if kind == 'ou' and who == 'all' and book.get('overUnder') is not None:
                    fd[side+'Odds'] = price; fd['total'] = float(book['overUnder'])
                if kind == 'ml' and side in ('home','away'): fd[side+'ML'] = price
            byname = {norm(p['name']): p['id'] for p in g['players']}
            names = ev.get('players') or {}
            found = {}
            for o in (ev.get('odds') or {}).values():
                stat = STAT_IDS.get(o.get('statID'))
                book = (o.get('byBookmaker') or {}).get('fanduel') or {}
                if not stat or o.get('periodID') != 'game' or o.get('betTypeID') != 'ou' or o.get('sideID') not in ('over','under'): continue
                if not book.get('available') or book.get('overUnder') is None or book.get('odds') is None: continue
                who = o.get('statEntityID', '')
                name = (names.get(who) or {}).get('name') or re.sub(r'_\d+_NFL$', '', who).replace('_', ' ')
                found.setdefault((norm(name), stat, float(book['overUnder'])), {})[o['sideID']] = int(book['odds'])
            lines = [{'id': byname[n], 's': st, 'line': pt, 'over': e['over'], 'under': e['under']}
                     for (n, st, pt), e in found.items() if n in byname and 'over' in e and 'under' in e]
            if lines: cache[g['id']] = {'at': NOW.strftime('%a %-I:%M %p ET'), 'lines': lines, 'fd': fd}
            print(g['a'], 'at', g['h'], '-', len(lines), 'FanDuel lines matched')
    except Exception as e:
        print('WARNING: odds feed failed:', e); note = 'FanDuel lines could not be loaded. Check your SportsGameOdds key and plan.'
json.dump(cache, open('lines.json','w'))
for g in out_games:
    c = cache.get(g['id'], {'lines': [], 'at': ''}); g['lines'] = c['lines']; g['at'] = c['at']
    fd = c.get('fd') or {}; g['market'].update(fd); g['source'] = 'FanDuel' if 'spread' in fd else 'market consensus'

def per_game(team, stat, positions):
    v = [sum(x) for x in zip(*[allowed[(team, stat, p)][-8:] for p in positions])]
    return float(np.mean(v)) if v else 0.0
DEF = {'Pass yards':('pass',['QB']), 'Pass TDs':('passtd',['QB']), 'Rush yards':('rush',['QB','RB','WR']),
       'Yards to WR':('recyd',['WR']), 'Yards to TE':('recyd',['TE']), 'Yards to RB':('recyd',['RB']), 'TDs allowed':('anytd',['QB','RB','WR','TE'])}
defense = {t: {} for t in NAMES}
for label, (st, ps) in DEF.items():
    vals = {t: per_game(t, st, ps) for t in NAMES}
    for rank_, t in enumerate(sorted(NAMES, key=vals.get), 1): defense[t][label] = [round(vals[t],1), rank_]

assert stats.season.max() == SEASON, 'no current season data; keeping the previous site'
DATA = {'built': NOW.strftime('%b %-d, %-I:%M %p'), 'games': out_games, 'dist': spread_q, 'bt': bt, 'note': note, 'noreport': noreport, 'sdm': sdm, 'sdt': sdt, 'gbt': gbt, 'def': defense, 'record': record_rows}
os.makedirs('site', exist_ok=True)
page = open('nfl_template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(DATA, separators=(',',':'), allow_nan=False).replace('</','<\\/'))
open('site/index.html','w',encoding='utf-8').write(page)
open('site/version.txt','w').write(DATA['built'])
print('built', len(out_games), 'games,', sum(len(g['players']) for g in out_games), 'players')
print('backtest [n, model, season avg, last 4]:', bt)
print('game model 2026 [wins, losses]:', gbt)
