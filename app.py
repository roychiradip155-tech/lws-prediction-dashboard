from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
st.set_page_config(page_title='7-Day LWS Forecast',page_icon='💧',layout='wide')
st.title('💧 7-Day Last Wash Soda Forecast')
st.caption('Seven direct Random Forest forecasts from today’s washer readings, assuming a planned wash-water schedule.')
@st.cache_resource
def load():return joblib.load(Path(__file__).with_name('lws_7day_models.joblib'))
p=load();uf=p['uf'];features=p['features'];drops=p['drops'];ctx=p['context'];lo,hi=p['water_bounds']
names=['L.T.','I-Wash','II-Wash','III-Wash','IV-Wash','V-Wash','VI-Wash','VII-Wash','VIII-Wash']
st.warning('Exploratory only: the 7-day uncertainty grows substantially with forecast horizon. Historical washer-status and process residence times are not verified.')
with st.form('forecast'):
 st.subheader('Today’s underflow soda')
 cols=st.columns(3);values=[]
 for i,(name,c) in enumerate(zip(names,uf)):
  default=ctx.get(c);text=cols[i%3].text_input(name,value=f'{default:.2f}' if default is not None else '',key=c)
  try:v=float(text) if text.strip() else np.nan
  except ValueError:v=np.nan
  values.append(v if np.isfinite(v) and v>0 else np.nan)
 today=st.number_input('Today’s wash water (m³/hr)',min_value=0.,value=float(ctx.get('Wash Water') or (lo+hi)/2),step=.5)
 st.subheader('Planned wash water for each of the next 7 days (m³/hr)')
 water=[];cols=st.columns(4)
 for h in range(1,8):
  water.append(cols[(h-1)%4].number_input(f'Day {h}',min_value=float(round(lo,2)),max_value=float(round(hi,2)),value=float(np.clip(today,lo,hi)),step=.5,key=f'w{h}'))
 go=st.form_submit_button('Predict next 7 days',type='primary')
if go:
 if not np.isfinite(values[0]) or not any(np.isfinite(v) for v in values[1:]) or today<=0:st.error('Enter valid L.T., at least one washer reading, and positive water.');st.stop()
 last=next(v for v in values[:0:-1] if np.isfinite(v))
 row={k:(np.nan if v is None else v) for k,v in ctx.items()}
 for c,v in zip(uf,values):row[c]=v
 for i,c in enumerate(drops):row[c]=values[i]-values[i+1] if np.isfinite(values[i]) and np.isfinite(values[i+1]) else np.nan
 row['Observed_Washer_Count']=sum(np.isfinite(v) for v in values[1:]);row['Current_LWS']=last;row['Wash Water']=today
 a=row.get('LWS_Lag_1',np.nan);b=row.get('Water_Lag_1',np.nan)
 row['LWS_Change_1D']=last-a if np.isfinite(a) else np.nan
 row['Water_Change_1D']=today-b if np.isfinite(b) else np.nan
 for n in (3,7):
  row[f'LWS_MA{n}']=np.nanmean([last]+[row.get(f'LWS_Lag_{i}',np.nan) for i in range(1,n)])
  row[f'Water_MA{n}']=np.nanmean([today]+[row.get(f'Water_Lag_{i}',np.nan) for i in range(1,n)])
 results=[]
 for h,w in enumerate(water,1):
  r=row.copy();r['Horizon_Water']=w
  y=float(last+p['models'][h].predict(pd.DataFrame([r])[features])[0])
  results.append({'Day':h,'Planned water (m³/hr)':w,'Predicted LWS':round(y,2),'Change vs today':round(y-last,2)})
 out=pd.DataFrame(results)
 a,b=st.columns(2);a.metric('Current provisional LWS',f'{last:.2f}');b.metric('Day 7 predicted LWS',f'{results[-1]["Predicted LWS"]:.2f}')
 st.line_chart(out.set_index('Day')['Predicted LWS']);st.dataframe(out,use_container_width=True,hide_index=True)
 st.download_button('Download 7-day forecast CSV',out.to_csv(index=False).encode(),file_name='LWS_7_day_forecast.csv',mime='text/csv')
 st.caption('Each day is predicted directly from today’s readings and that day’s proposed water; future washer readings and changes in other conditions are unknown. Changing water is a scenario association, not a proven causal response.')
 st.warning('Lag features are fixed to historical context ending '+p['history_end']+'. Update with actual recent history before using for current-day operations.')
