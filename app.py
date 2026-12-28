import io
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title='LWS Prediction Studio', page_icon='💧', layout='wide')
st.title('LWS Prediction Studio')
st.caption('Next-day last wash soda | Random Forest residual model | Exploratory analysis')
st.warning('Use only on an organization-approved, access-controlled deployment. A private GitHub repository does not make a Streamlit app private.')
UF=['Decanter Underflow Soda']+[f'{x} Wash Underflow Soda' for x in ['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth']]
NAMES=['L.T.','I-Wash','II-Wash','III-Wash','IV-Wash','V-Wash','VI-Wash','VII-Wash','VIII-Wash']
LAGS=[1,2,3,5,7]
DROPS=[f'Soda_Drop_{i}_{i+1}' for i in range(8)]
LAG_FEATURES=[v for lag in LAGS for v in (f'LWS_Lag_{lag}',f'Water_Lag_{lag}')]
FEATURES=UF+DROPS+['Wash Water','Observed_Washer_Count']+LAG_FEATURES+['Current_LWS','LWS_MA3','LWS_MA7','Water_MA3','Water_MA7','LWS_Change_1D','Water_Change_1D','Next_Day_Water']

@st.cache_data(show_spinner=False)
def prepare(raw):
    df=pd.read_excel(io.BytesIO(raw),sheet_name='Master Cleaned',engine='openpyxl')
    needed=['Date','Wash Water','Last_Observed_UF_Soda']+UF
    absent=[x for x in needed if x not in df.columns]
    if absent: raise ValueError('Missing columns: '+', '.join(absent))
    df['Date']=pd.to_datetime(df['Date'],errors='coerce')
    df=df.dropna(subset=['Date']).sort_values('Date').drop_duplicates('Date')
    for c in needed[1:]:
        df[c]=pd.to_numeric(df[c],errors='coerce')
        df.loc[df[c]<=0,c]=np.nan
    for i,c in enumerate(DROPS): df[c]=df[UF[i]]-df[UF[i+1]]
    df['Observed_Washer_Count']=df[UF[1:]].notna().sum(axis=1)
    df['Current_LWS']=df['Last_Observed_UF_Soda']
    df=df.set_index('Date').asfreq('D')
    for lag in LAGS:
        df[f'LWS_Lag_{lag}']=df['Current_LWS'].shift(lag)
        df[f'Water_Lag_{lag}']=df['Wash Water'].shift(lag)
    for n in [3,7]:
        df[f'LWS_MA{n}']=df['Current_LWS'].rolling(n,min_periods=2 if n==3 else 3).mean()
        df[f'Water_MA{n}']=df['Wash Water'].rolling(n,min_periods=2 if n==3 else 3).mean()
    df['LWS_Change_1D']=df['Current_LWS']-df['LWS_Lag_1']
    df['Water_Change_1D']=df['Wash Water']-df['Water_Lag_1']
    df['Next_Day_LWS']=df['Current_LWS'].shift(-1)
    df['Next_Day_Water']=df['Wash Water'].shift(-1)
    df['LWS_Delta']=df['Next_Day_LWS']-df['Current_LWS']
    model_df=df.dropna(subset=['Current_LWS','Next_Day_LWS','Next_Day_Water','Decanter Underflow Soda']).copy()
    if len(model_df)<100: raise ValueError('Fewer than 100 usable daily records.')
    return df,model_df

@st.cache_resource(show_spinner='Training Random Forest...')
def train(raw):
    daily,model_df=prepare(raw)
    split=int(len(model_df)*.8)
    train_df,test_df=model_df.iloc[:split],model_df.iloc[split:]
    pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('model',RandomForestRegressor(n_estimators=300,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1))])
    pipe.fit(train_df[FEATURES],train_df['LWS_Delta'])
    pred=test_df['Current_LWS'].values+pipe.predict(test_df[FEATURES])
    y=test_df['Next_Day_LWS'].values
    metrics={'MAE':mean_absolute_error(y,pred),'RMSE':np.sqrt(mean_squared_error(y,pred)),'R2':r2_score(y,pred),'Baseline MAE':mean_absolute_error(y,test_df['Current_LWS'].values)}
    return pipe,daily,model_df,test_df,pred,metrics

file=st.file_uploader('Upload LWS_Combined_Cleaned_ML_Dataset.xlsx (Master Cleaned sheet)',type=['xlsx'])
if not file:
    st.info('Upload the historical workbook to train the model within this session. Do not commit the workbook to GitHub.')
    st.stop()
raw=file.getvalue()
try: model,daily,model_df,test_df,test_pred,metrics=train(raw)
except Exception as e:
    st.error(f'Unable to train: {e}')
    st.stop()

c1,c2,c3,c4=st.columns(4)
for col,(name,val) in zip([c1,c2,c3,c4],metrics.items()):col.metric(name,f'{val:.3f}')
st.caption(f'{len(model_df):,} daily pairs | chronological 80/20 split | test period {test_df.index.min().date()} to {test_df.index.max().date()}')
st.caption('These metrics are for this uploaded workbook and model configuration, not independent production validation.')
with st.expander('Historical test performance'):
    chart=pd.DataFrame({'Actual LWS':test_df['Next_Day_LWS'].values,'Predicted LWS':test_pred},index=test_df.index+pd.Timedelta(days=1))
    st.line_chart(chart)

st.subheader('Operating inputs')
st.caption('Enter TODAY’s readings. Leave a washer blank if unavailable. Missing readings do not prove a washer is offline.')
valid_history=daily.dropna(subset=['Current_LWS'])
latest=valid_history.iloc[-1]
with st.form('prediction_form'):
    cols=st.columns(3)
    inputs={}
    for i,(name,col) in enumerate(zip(NAMES,UF)):
        v=latest[col]
        text=cols[i%3].text_input(f'{name} underflow soda',value='' if pd.isna(v) else f'{float(v):.2f}',key=col)
        try: inputs[col]=float(text) if text.strip() else np.nan
        except ValueError:inputs[col]=np.nan
    current_default=float(latest['Wash Water']) if pd.notna(latest['Wash Water']) else float(model_df['Wash Water'].median())
    current_water=st.number_input('Today wash water (m³/hr)',min_value=0.0,value=current_default,step=0.5)
    water_lo=float(model_df['Next_Day_Water'].quantile(.01));water_hi=float(model_df['Next_Day_Water'].quantile(.99))
    if water_hi<=water_lo:water_hi=water_lo+1
    proposed=st.slider('Proposed next-day wash water (m³/hr)',min_value=round(water_lo,2),max_value=round(water_hi,2),value=float(np.clip(current_default,water_lo,water_hi)),step=0.1)
    submitted=st.form_submit_button('Predict next-day LWS',type='primary')

if submitted:
    values=[inputs[c] if np.isfinite(inputs[c]) and inputs[c]>0 else np.nan for c in UF]
    available=[v for v in values[1:] if np.isfinite(v)]
    if not np.isfinite(values[0]) or not available or current_water<=0:
        st.error('Enter positive L.T. soda, at least one washer soda reading, and positive current wash water.')
        st.stop()
    # Current day input; prior-day lags from history. If forecasting historical dates, these must be updated.
    base=latest.copy()
    for c,v in zip(UF,values):base[c]=v
    for i,c in enumerate(DROPS):base[c]=values[i]-values[i+1] if np.isfinite(values[i]) and np.isfinite(values[i+1]) else np.nan
    base['Observed_Washer_Count']=len(available)
    base['Current_LWS']=available[-1]
    base['Wash Water']=current_water
    base['LWS_Change_1D']=base['Current_LWS']-base['LWS_Lag_1'] if pd.notna(base['LWS_Lag_1']) else np.nan
    base['Water_Change_1D']=current_water-base['Water_Lag_1'] if pd.notna(base['Water_Lag_1']) else np.nan
    for n in (3,7):
        base[f'LWS_MA{n}']=np.nanmean([base['Current_LWS']]+[base.get(f'LWS_Lag_{i}',np.nan) for i in range(1,n)])
        base[f'Water_MA{n}']=np.nanmean([current_water]+[base.get(f'Water_Lag_{i}',np.nan) for i in range(1,n)])
    scenarios=np.linspace(water_lo,water_hi,80)
    rows=[]
    for w in scenarios:
        r=base.copy();r['Next_Day_Water']=float(w);rows.append(r)
    scenarios_df=pd.DataFrame(rows)[FEATURES]
    curve=base['Current_LWS']+model.predict(scenarios_df)
    selected=base.copy();selected['Next_Day_Water']=proposed
    prediction=float(base['Current_LWS']+model.predict(pd.DataFrame([selected])[FEATURES])[0])
    p1,p2,p3=st.columns(3)
    p1.metric('Current provisional LWS',f'{base["Current_LWS"]:.2f}')
    p2.metric('Predicted next-day LWS',f'{prediction:.2f}')
    p3.metric('Predicted change',f'{prediction-base["Current_LWS"]:+.2f}')
    st.subheader('Wash-water scenario sensitivity')
    st.line_chart(pd.DataFrame({'Predicted LWS':curve},index=pd.Index(scenarios,name='Next-day wash water (m³/hr)')))
    st.caption('The response is an observational model estimate, not a causal water-demand curve. Random Forest may produce flat or non-monotonic segments.')
    export=pd.DataFrame({'Proposed_Wash_Water_m3hr':scenarios,'Predicted_Next_Day_LWS':curve})
    st.download_button('Download scenario CSV',export.to_csv(index=False).encode(),file_name='lws_water_scenarios.csv',mime='text/csv')
    if metrics['MAE']>=metrics['Baseline MAE']:st.warning('This model does not outperform persistence on the holdout period. Do not use it for operating setpoints.')
    st.warning('Last observed positive UF is a provisional target. Actual washer status and residence time are not yet modeled. Lag inputs are taken from the latest historical day, so update the dataset before live use.')
