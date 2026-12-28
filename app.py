import numpy as np
import pandas as pd
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title='LWS Prediction Studio',page_icon='💧',layout='wide')
st.title('💧 Last Wash Soda Prediction Studio')
st.caption('Next-day prediction | Random Forest | Washer underflow soda and wash-water scenarios')
@st.cache_resource
def load(): return joblib.load(Path(__file__).with_name('lws_rf_model.joblib'))
try: pack=load()
except Exception as e:
 st.error(f'Model file unavailable: {e}');st.stop()
model=pack['model']; features=pack['features']; uf=pack['uf']; drops=pack['drops']; context=pack['context']; lo,hi=pack['water_bounds']
names=['L.T.','I-Wash','II-Wash','III-Wash','IV-Wash','V-Wash','VI-Wash','VII-Wash','VIII-Wash']
st.info('Enter today’s underflow soda readings. Blank readings are treated as unavailable, not as proof of a washer being offline.')
with st.form('inputs'):
 cols=st.columns(3)
 values=[]
 for i,(name,c) in enumerate(zip(names,uf)):
  default=context.get(c)
  s=cols[i%3].text_input(f'{name} UF soda',value=f'{default:.2f}' if default is not None else '',key=c)
  try: v=float(s) if s.strip() else np.nan
  except ValueError:v=np.nan
  values.append(v if np.isfinite(v) and v>0 else np.nan)
 current_default=context.get('Wash Water') or (lo+hi)/2
 today=st.number_input('Today’s wash water (m³/hr)',min_value=0.0,value=float(current_default),step=0.5)
 proposed=st.slider('Proposed next-day wash water (m³/hr)',min_value=float(round(lo,2)),max_value=float(round(hi,2)),value=float(np.clip(current_default,lo,hi)),step=0.1)
 run=st.form_submit_button('Predict next-day LWS',type='primary')

if run:
 if not np.isfinite(values[0]) or not any(np.isfinite(v) for v in values[1:]) or today<=0:
  st.error('Provide positive L.T. soda, at least one washer UF soda, and positive wash water.');st.stop()
 last=next(v for v in values[:0:-1] if np.isfinite(v))
 row={k:(np.nan if v is None else v) for k,v in context.items()}
 for c,v in zip(uf,values):row[c]=v
 for i,c in enumerate(drops):row[c]=values[i]-values[i+1] if np.isfinite(values[i]) and np.isfinite(values[i+1]) else np.nan
 row['Observed_Washer_Count']=sum(np.isfinite(v) for v in values[1:]);row['Current_LWS']=last;row['Wash Water']=today
 lag=row.get('LWS_Lag_1',np.nan);waterlag=row.get('Water_Lag_1',np.nan)
 row['LWS_Change_1D']=last-lag if np.isfinite(lag) else np.nan
 row['Water_Change_1D']=today-waterlag if np.isfinite(waterlag) else np.nan
 for n in [3,7]:
  row[f'LWS_MA{n}']=np.nanmean([last]+[row.get(f'LWS_Lag_{i}',np.nan) for i in range(1,n)])
  row[f'Water_MA{n}']=np.nanmean([today]+[row.get(f'Water_Lag_{i}',np.nan) for i in range(1,n)])
 def predict(waters):
  rows=[]
  for w in waters:
   r=row.copy();r['Next_Day_Water']=float(w);rows.append(r)
  return last+model.predict(pd.DataFrame(rows)[features])
 prediction=float(predict([proposed])[0]); waters=np.linspace(lo,hi,100); outcomes=predict(waters)
 a,b,c=st.columns(3)
 a.metric('Current provisional LWS',f'{last:.2f}')
 b.metric('Predicted next-day LWS',f'{prediction:.2f}')
 c.metric('Predicted change',f'{prediction-last:+.2f}')
 st.subheader('Change wash water and compare predicted LWS')
 st.line_chart(pd.DataFrame({'Predicted LWS':outcomes},index=pd.Index(waters,name='Next-day wash water (m³/hr)')))
 scenario=pd.DataFrame({'Wash water (m³/hr)':waters,'Predicted next-day LWS':outcomes})
 st.download_button('Download scenarios (CSV)',scenario.to_csv(index=False).encode(),file_name='LWS_scenarios.csv',mime='text/csv')
 st.warning('The water sensitivity is an observational model response, not a causal prediction or recommended operating setpoint. Actual washer count is not verified. Historical lag values are fixed at '+pack['history_end']+' and must be updated for reliable live forecasts.')
else:
 st.caption('Click Predict after entering the readings. The water slider is restricted to the central 98% of historical flows.')
