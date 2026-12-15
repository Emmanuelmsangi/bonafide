import json, os, statistics
from datetime import datetime, timezone
from pathlib import Path
import requests
import pandas as pd

OUT=Path("data/predictions.json")
HEADERS={"User-Agent":"Bonafide-AI-American-Football-Predictor/1.0"}
YEAR=datetime.now(timezone.utc).year

def fetch(url, headers=None, params=None):
    r=requests.get(url,headers=headers or HEADERS,params=params,timeout=60)
    r.raise_for_status()
    return r.json()

def rolling(team, games):
    rows=[]
    for g in games:
        if g["home"]==team:
            rows.append((g["date"],g["home_points"],g["away_points"]))
        elif g["away"]==team:
            rows.append((g["date"],g["away_points"],g["home_points"]))
    return sorted(rows,key=lambda x:x[0],reverse=True)[:5]

def volatility_buffer(values):
    if len(values)<3: return 6.0
    sd=statistics.pstdev(values)
    return round(max(3.5,min(8.0,2.5+0.30*sd)),1)

def project(game, history, league):
    home,away=game["home"],game["away"]
    hf,af=rolling(home,history),rolling(away,history)
    if min(len(hf),len(af))<3: return None
    avg=lambda rows,i:sum(x[i] for x in rows)/len(rows)
    league_scores=[x[i] for x in history[-500:] for i in (1,2)]
    baseline=statistics.mean(league_scores) if league_scores else (22 if league=="NFL" else 28)
    # Blend recent team offense with opponent points allowed; mild regression avoids overreacting.
    hp=.85*(.58*avg(hf,1)+.42*avg(af,2)+1.25)+.15*baseline
    ap=.85*(.58*avg(af,1)+.42*avg(hf,2))+.15*baseline
    totalbuf=volatility_buffer([x[1]+x[2] for x in hf+af])
    homebuf=volatility_buffer([x[1] for x in hf]+[x[2] for x in af])
    awaybuf=volatility_buffer([x[1] for x in af]+[x[2] for x in hf])
    n=min(len(hf),len(af))
    return {"id":str(game.get("id") or f"{league}-{game['date']}-{away}-{home}"),
      "league":league,"date":game["date"],"home":home,"away":away,
      "home_points":round(hp,1),"away_points":round(ap,1),"total_points":round(hp+ap,1),
      "home_buffer":homebuf,"away_buffer":awaybuf,"total_buffer":totalbuf,
      "sample":n,"valid_total":True,"valid_home":True,"valid_away":True,
      "confidence_score":round(max(0,100-abs(totalbuf-4.5)*7-(5-n)*9),1),
      "confidence":"HIGH" if n==5 and max(totalbuf,homebuf,awaybuf)<=5.5 else "MEDIUM",
      "rank_score":round(n*10-totalbuf,1)}

def nfl():
    df=pd.read_csv("https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv")
    needed={"game_type","gameday","home_team","away_team","home_score","away_score"}
    if not needed.issubset(df.columns): raise ValueError("nflverse schedule file columns changed")
    history=[]; future=[]
    for _,r in df.iterrows():
        if r["game_type"] not in ("REG","WC","DIV","CON","SB") or pd.isna(r["gameday"]): continue
        dt=pd.to_datetime(r["gameday"],utc=True,errors="coerce")
        if pd.isna(dt): continue
        g={"date":dt.isoformat(),"home":str(r["home_team"]),"away":str(r["away_team"]),
           "home_points":None if pd.isna(r["home_score"]) else float(r["home_score"]),
           "away_points":None if pd.isna(r["away_score"]) else float(r["away_score"])}
        if g["home_points"] is not None and g["away_points"] is not None: history.append(g)
        elif dt>=pd.Timestamp.now(tz="UTC"): future.append(g)
    history.sort(key=lambda x:x["date"])
    result=[]
    for g in future:
        p=project(g,history,"NFL")
        if p: result.append(p)
    return result

def ncaa():
    key=os.getenv("CFBD_API_KEY")
    if not key: return [],"CFBD_API_KEY is not configured; NCAA feed skipped."
    headers={"Authorization":"Bearer "+key,"User-Agent":HEADERS["User-Agent"]}
    history=[]; future=[]
    for year in range(max(2014,YEAR-3),YEAR+1):
        for phase in ("regular","postseason"):
            try: games=fetch("https://api.collegefootballdata.com/games",headers,{"year":year,"seasonType":phase,"classification":"fbs"})
            except Exception as e:
                if year==YEAR: print(f"College {year} {phase}: {e}")
                continue
            for g in games:
                home,away=g.get("homeTeam"),g.get("awayTeam")
                dt=g.get("startDate")
                if not home or not away or not dt: continue
                item={"id":g.get("id"),"date":dt,"home":home,"away":away,
                      "home_points":None if g.get("homePoints") is None else float(g["homePoints"]),
                      "away_points":None if g.get("awayPoints") is None else float(g["awayPoints"])}
                if item["home_points"] is not None and item["away_points"] is not None: history.append(item)
                else:
                    try:
                        if datetime.fromisoformat(dt.replace("Z","+00:00"))>=datetime.now(timezone.utc): future.append(item)
                    except ValueError: pass
    history.sort(key=lambda x:x["date"])
    result=[]
    for g in future:
        p=project(g,history,"NCAA")
        if p: result.append(p)
    return result,"CollegeFootballData regular season and postseason schedules."

def main():
    games=[]; notes=[]
    try:
        result=nfl(); games.extend(result); notes.append(f"NFL: {len(result)} fixtures projected.")
    except Exception as e: notes.append(f"NFL feed unavailable: {e}")
    try:
        result,note=ncaa(); games.extend(result); notes.append(f"NCAA: {len(result)} fixtures projected. {note}")
    except Exception as e: notes.append(f"NCAA feed unavailable: {e}")
    games.sort(key=lambda x:x["date"])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    payload={"generated_at":datetime.now(timezone.utc).isoformat(),"games":games,
      "notice":" ".join(notes)+" Projections are estimates, not odds or guarantees. Enter your sportsbook line; PASS is deliberate when the model edge is too small."}
    OUT.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(payload["notice"])
    print(f"Published {len(games)} total fixtures.")
if __name__=="__main__": main()
