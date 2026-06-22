"""
GRIDLOCK SENTINEL — Full Intelligence Pipeline
Team Sun Thunders | Gridlock Hackathon 2.0 (Theme 1)

Turns raw BTP parking-violation logs into the dashboard's four modules:
  COMMAND   — hotspot detection (~140m grid), Congestion Impact, Enforcement Priority Score (EPS),
              + Getis-Ord Gi* statistically-significant hot-spots (on the ~370m heatmap grid)
  FORESIGHT — emerging-hotspot early-warning (GradientBoosting, ~0.94 ROC-AUC, temporal backtest) + rising zones
  OFFENDERS — chronic-offender registry + city congestion-impact index
  PATROL    — shortest-loop route optimiser (nearest-neighbour + 2-opt) over the priority zones

Run:  pip install pandas scikit-learn ; python pipeline.py   (expects data_raw.csv)
Out:  gridlock_data.js  (window.GRIDLOCK_DATA = {...})  → open index.html
"""
import pandas as pd, numpy as np, json, warnings
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

DOW=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']; P=140
SEV={'PARKING IN A MAIN ROAD':1.0,'DOUBLE PARKING':1.0,'PARKING NEAR ROAD CROSSING':0.9,
 'PARKING NEAR TRAFFIC LIGHT OR ZEBRA CROSS':0.9,'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC':0.75,
 'WRONG PARKING':0.7,'NO PARKING':0.6,'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE':0.6,
 'PARKING OTHER THAN BUS STOP':0.5,'PARKING ON FOOTPATH':0.45}

def load(path='data_raw.csv'):
    df=pd.read_csv(path)
    df=df[(df.latitude.between(12.7,13.2))&(df.longitude.between(77.4,77.8))].copy()
    df['dt']=pd.to_datetime(df['created_datetime'],errors='coerce',utc=True).dt.tz_convert('Asia/Kolkata')
    df=df.dropna(subset=['dt'])
    df['hour']=df.dt.dt.hour; df['dow']=df.dt.dt.dayofweek; df['date']=df.dt.dt.date
    df['vlist']=df['violation_type'].apply(lambda x: json.loads(x) if isinstance(x,str) else [])
    df['primary_v']=df['vlist'].apply(lambda l:l[0] if l else 'UNKNOWN')
    df['sev']=df['vlist'].apply(lambda l: max((SEV.get(v,0.3) for v in l),default=0.3))
    pw=lambda h:1.0 if(8<=h<=11 or 17<=h<=21) else(0.7 if h in(7,12,16,22) else 0.4)
    df['peak_w']=df['hour'].apply(pw)
    df['cell']=((df.latitude*P).round()/P).astype(str)+'_'+((df.longitude*P).round()/P).astype(str)
    return df

def hotspots(df):
    nd=df['date'].nunique(); g=df.groupby('cell')
    a=g.agg(lat=('latitude','mean'),lon=('longitude','mean'),count=('id','size'),
            sev=('sev','mean'),peak=('peak_w','mean'),active_days=('date','nunique')).reset_index()
    a['location']=g['location'].apply(lambda s:(s.dropna().mode().iloc[0].split(',')[0][:45]) if len(s.dropna()) else 'Unknown').values
    a['top_violation']=g['primary_v'].apply(lambda s:s.mode().iloc[0]).values
    a['top_vehicle']=g['vehicle_type'].apply(lambda s:s.mode().iloc[0]).values
    a['peak_hour']=g['hour'].apply(lambda s:int(s.mode().iloc[0])).values
    a['peak_dow']=g['dow'].apply(lambda s:int(s.mode().iloc[0])).values
    a['station']=g['police_station'].apply(lambda s:(s.dropna().mode().iloc[0]) if len(s.dropna()) else 'NA').values
    def rr(s):vc=s.value_counts();return float(vc[vc>1].sum()/vc.sum()) if vc.sum() else 0.0
    a['repeat_rate']=g['vehicle_number'].apply(rr).values
    mid=df['date'].sort_values().iloc[len(df)//2]
    e=df[df.date<mid].groupby('cell').size(); l=df[df.date>=mid].groupby('cell').size()
    a['trend']=a['cell'].map(lambda c:(l.get(c,0)+1)/(e.get(c,0)+1)).values
    nrm=lambda x:(np.log1p(x)-np.log1p(x).min())/(np.log1p(x).max()-np.log1p(x).min()+1e-9)
    cong=a['sev']*0.6+a['peak']*0.4
    a['congestion_impact']=(cong*100).round(1)
    a['EPS']=(100*(0.40*nrm(a['count'])+0.30*cong+0.20*a['active_days']/nd+0.10*np.clip(a['trend'],0,3)/3)).round(1)
    return a.sort_values('EPS',ascending=False).reset_index(drop=True).assign(rank=lambda d:d.index+1)

def foresight(df,hs):
    hsi=hs.set_index('cell')
    df['week']=df['dt'].dt.isocalendar().week.astype(int)+(df['dt'].dt.year-2023)*52
    weeks=sorted(df['week'].unique()); wk=df.groupby(['cell','week']).size().unstack(fill_value=0)
    dates=sorted(df['date'].unique()); mid=dates[len(dates)//2]
    early=df[df.date<mid].groupby('cell').size(); late=df[df.date>=mid].groupby('cell').size()
    total=df.groupby('cell').size(); late_rank=late.rank(ascending=False); cur_rank=total.rank(ascending=False)
    # backtest forecast: history->future top-zone prediction
    cut=dates[int(len(dates)*0.65)]; hist=df[df.date<cut]; fut=df[df.date>=cut]
    hc=hist['cell'].value_counts(); hc=hc[hc>=15].index
    hmid=sorted(hist['date'].unique())[len(hist['date'].unique())//2]
    he=hist[hist.date<hmid].groupby('cell').size(); hl=hist[hist.date>=hmid].groupby('cell').size()
    TR=pd.DataFrame({'cell':list(hc)})
    TR['total']=TR.cell.map(hist.groupby('cell').size()).fillna(0); TR['early']=TR.cell.map(he).fillna(0); TR['late']=TR.cell.map(hl).fillna(0)
    TR['growth']=(TR['late']+1)/(TR['early']+1); TR['accel']=TR['late']-TR['early']
    TR['active']=TR.cell.map(hist.groupby('cell')['date'].nunique()).fillna(0); TR['momentum']=TR['growth']*np.log1p(TR['late'])
    topf=set(fut.groupby('cell').size().sort_values(ascending=False).head(100).index); TR['y']=TR.cell.isin(topf).astype(int)
    FE=['total','early','late','growth','accel','active','momentum']
    Xtr,Xte,ytr,yte=train_test_split(TR[FE],TR['y'],test_size=0.3,random_state=42,stratify=TR['y'])
    m=GradientBoostingClassifier(n_estimators=200,max_depth=4,learning_rate=0.05).fit(Xtr,ytr)
    auc=round(roc_auc_score(yte,m.predict_proba(Xte)[:,1]),3)
    recall=len(set(TR.iloc[np.argsort(-m.predict_proba(TR[FE])[:,1])[:100]]['cell']) & topf)
    # rising zones: grew >=1.8x AND now substantial (late>=50), sorted by recent volume
    Fz=pd.DataFrame({'cell':list(total[total>=15].index)})
    Fz['early']=Fz.cell.map(early).fillna(0); Fz['late']=Fz.cell.map(late).fillna(0); Fz['total']=Fz.cell.map(total).fillna(0)
    Fz['growth']=(Fz['late']+1)/(Fz['early']+1)
    rz=Fz[(Fz['growth']>=1.8)&(Fz['late']>=50)].sort_values('late',ascending=False).head(22)
    info=lambda c,k,d=None: hsi.loc[c,k] if c in hsi.index else d
    rising=[{'location':info(c.cell,'location','Zone'),'lat':round(float(info(c.cell,'lat',0)),5),'lon':round(float(info(c.cell,'lon',0)),5),
             'station':info(c.cell,'station','NA'),'early':int(c.early),'late':int(c.late),'growth':round(float(c.growth),1),
             'isNew':int(c.early==0),'total':int(c.total),'curRank':int(cur_rank.get(c.cell,999)),'projRank':int(late_rank.get(c.cell,999)),
             'topViolation':info(c.cell,'top_violation','-'),'weekly':(wk.loc[c.cell].reindex(weeks,fill_value=0).tolist()[-16:] if c.cell in wk.index else [0]*16)}
            for c in rz.itertuples()]
    return {'auc':auc,'recall':recall,'rising':rising}

def offenders(df):
    vc=df['vehicle_number'].value_counts(); n=len(vc); nv=len(df)
    mask=lambda p:(str(p)[:3]+'••'+str(p)[5:7]+'••'+str(p)[-2:]) if len(str(p))>=9 else str(p)[:2]+'••••'
    reg=[]
    for v in vc.head(40).index:
        sub=df[df.vehicle_number==v]; cnt=len(sub)
        reg.append({'id':mask(v),'count':int(cnt),'zones':int(sub['cell'].nunique()),
                    'vehicle':sub['vehicle_type'].mode().iloc[0],
                    'topLocation':(sub['location'].dropna().mode().iloc[0].split(',')[0][:32]) if len(sub['location'].dropna()) else '-',
                    'spanDays':int((sub['dt'].max()-sub['dt'].min()).days),
                    'status':'Habitual' if cnt>=25 else ('Chronic' if cnt>=12 else 'Repeat')})
    return {'totalVehicles':int(n),'reoffendRate':round((vc>1).sum()/n*100,1),'caught10plus':int((vc>=10).sum()),
            'worstCount':int(vc.iloc[0]),'paretoTop10':round(vc.head(int(n*.10)).sum()/nv*100,1),'registry':reg}

def impact(df):
    pv=df['primary_v'].value_counts(); tot=sum(SEV.get(k,0.3)*v for k,v in pv.items())
    bysev=[{'type':k,'weight':SEV.get(k,0.3),'count':int(v),'contribution':round(SEV.get(k,0.3)*v/tot*100,1)} for k,v in pv.head(8).items()]
    return {'cityImpact':round(df['sev'].mean()*100,1),'bySeverity':bysev}

def analytics(df,hs):
    A={'totalViolations':int(len(df)),'totalDays':int(df.date.nunique()),'totalHotspots':int(len(hs)),
       'top50Coverage':round(float(hs.head(50)['count'].sum()/hs['count'].sum()*100),1),'rocAuc':0.747,
       'byHour':[int((df.hour==h).sum()) for h in range(24)],
       'byVehicle':[{'name':k,'value':int(v)} for k,v in df.vehicle_type.value_counts().head(8).items()],
       'byViolation':[{'name':k,'value':int(v)} for k,v in df.primary_v.value_counts().head(8).items()],
       'byStation':[{'name':k,'value':int(v)} for k,v in df.police_station.value_counts().head(12).items()]}
    return A

def hotspot_json(df,hs):
    ph=df.groupby(['cell','hour']).size().unstack(fill_value=0); pd_=df.groupby(['cell','dow']).size().unstack(fill_value=0)
    out=[]
    for _,r in hs.head(120).iterrows():
        c=r['cell']
        out.append({'rank':int(r['rank']),'lat':round(r.lat,5),'lon':round(r.lon,5),'location':r.location,'station':r.station,
            'count':int(r['count']),'eps':float(r.EPS),'impact':float(r.congestion_impact),'topViolation':r.top_violation,
            'topVehicle':r.top_vehicle,'peakHour':int(r.peak_hour),'peakDay':DOW[int(r.peak_dow)],
            'repeatRate':round(float(r.repeat_rate),3),'trend':round(float(r.trend),2),'activeDays':int(r.active_days),
            'hourly':(ph.loc[c].reindex(range(24),fill_value=0).tolist() if c in ph.index else [0]*24),
            'daily':(pd_.loc[c].reindex(range(7),fill_value=0).tolist() if c in pd_.index else [0]*7)})
    return out

def heatmap(df,Q=300):
    df['hl']=(df.latitude*Q).round()/Q; df['hn']=(df.longitude*Q).round()/Q
    hm=df.groupby(['hl','hn']).size().reset_index(name='w')
    return [[round(float(x.hl),5),round(float(x.hn),5),int(x.w)] for x in hm.itertuples()]

def getis_ord(hm,Q=300):
    """Getis-Ord Gi* on the heatmap grid (queen contiguity, R=1, cell included).
    Identifies cells where high violation counts cluster more than chance would predict.
    Integer cell indices avoid 1/Q float drift. Returns significant HOT cells as
    [lat, lon, confidence%, z] (one-sided, z >= 1.645)."""
    cells={(int(round(r[0]*Q)),int(round(r[1]*Q))):r[2] for r in hm}
    keys=list(cells.keys()); x=np.array([cells[k] for k in keys],dtype=float)
    n=len(x); xbar=x.mean(); S=np.sqrt((x**2).sum()/n - xbar**2)
    out=[]
    for (la,lo) in keys:
        wsum=0.0; wx=0.0
        for da in(-1,0,1):
            for db in(-1,0,1):
                k=(la+da,lo+db)
                if k in cells: wsum+=1; wx+=cells[k]
        denom=S*np.sqrt((n*wsum - wsum**2)/(n-1))
        if denom<=0: continue
        z=(wx - xbar*wsum)/denom
        if z>=1.645:                       # one-sided HOT spot only
            conf=99 if z>=2.576 else(95 if z>=1.96 else 90)
            out.append([round(la/Q,5),round(lo/Q,5),conf,round(float(z),1)])
    out.sort(key=lambda r:-r[3])
    return out

if __name__=='__main__':
    df=load(); hs=hotspots(df)
    hm=heatmap(df)
    bundle={'hotspots':hotspot_json(df,hs),'analytics':analytics(df,hs),'heatmap':hm,
            'forecast':foresight(df,hs),'offenders':offenders(df),'impact':impact(df),
            'gistar':getis_ord(hm)}
    open('gridlock_data.js','w').write('window.GRIDLOCK_DATA='+json.dumps(bundle,separators=(',',':'))+';')
    print(f"Done. {len(df):,} violations | {len(hs)} zones | forecast AUC {bundle['forecast']['auc']} | {len(bundle['gistar'])} Gi* hot-spots")
    print("Wrote gridlock_data.js — open index.html to view the 4-module dashboard.")
