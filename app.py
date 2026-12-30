import io
import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title='LWS Hybrid Forecast',layout='wide')
st.title('LWS Hybrid | Next-day forecast')
st.caption('Research-only model. Eight-washer data, historical LWS and wash-water lags. Not a validated control recommendation.')

@st.cache_data(show_spinner=False)
def prepare(raw):
    df=raw.copy()
    df['Date']=pd.to_datetime(df['Date'],errors='coerce')
    df=df.dropna(subset=['Date']).sort_values('Date').drop_duplicates('Date',keep='last').set_index('Date')
    df=df.reindex(pd.date_range(df.index.min(),df.index.max(),freq='D'))
    df.index.name='Date'
    washers=['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth']
    dec='Decanter Underflow Soda'; uf=[w+' Wash Underflow Soda' for w in washers]; of=[w+' Wash Overflow Soda' for w in washers]
    water='Wash Water';target='Last_Observed_UF_Soda'
    required=[dec]+uf+of+[water,target]
    missing=[c for c in required if c not in df.columns]
    if missing:raise ValueError('Missing columns: '+', '.join(missing))
    for col in required:df[col]=pd.to_numeric(df[col],errors='coerce')
    for col in [dec]+uf+of+[water]:df.loc[df[col]==0,col]=np.nan
    df.loc[df[target]<=0,target]=np.nan
    for lag in [1,2,3,5,7,10,14]:df['LWS_Lag_'+str(lag)]=df[target].shift(lag)
    for window in [3,5,7,14]:
        df['LWS_Rolling_Mean_'+str(window)]=df[target].rolling(window,min_periods=window).mean()
        df['LWS_Rolling_Std_'+str(window)]=df[target].rolling(window,min_periods=window).std()
    for lag in [1,3,7]:df['LWS_Change_'+str(lag)+'D']=df[target]-df[target].shift(lag)
    df['LWS_Trend_3D']=df[target]-df['LWS_Rolling_Mean_3']
    for col in [dec]+uf+of:
        for lag in [1,2,3,5,7]:df[col+'_Lag_'+str(lag)]=df[col].shift(lag)
        for lag in [1,3]:df[col+'_Change_'+str(lag)+'D']=df[col]-df[col].shift(lag)
        df[col+'_Rolling_3D']=df[col].rolling(3,min_periods=3).mean()
    previous=dec
    for i,current in enumerate(uf):
        df['Soda_Reduction_Stage_'+str(i+1)]=df[previous]-df[current]
        previous=current
    df['Overall_Soda_Reduction']=df[dec]-df[uf[-1]]
    df['Overall_Soda_Reduction_Ratio']=df['Overall_Soda_Reduction']/df[dec].replace(0,np.nan)
    for lag in [1,2,3,4,5,6,7,10,14]:df['Wash_Water_Lag_'+str(lag)]=df[water].shift(lag)
    for window in [3,5,7,14]:df['Wash_Water_Rolling_'+str(window)]=df[water].rolling(window,min_periods=window).mean()
    for lag in [1,3,7]:df['Wash_Water_Change_'+str(lag)+'D']=df[water]-df[water].shift(lag)
    df['Water_to_Decanter_Soda']=df[water]/df[dec].replace(0,np.nan)
    df['Water_x_Decanter_Soda']=df[water]*df[dec]
    df['Water_x_LWS']=df[water]*df[target]
    df['Water_to_LWS']=df[water]/df[target].replace(0,np.nan)
    df['Month']=df.index.month;df['Day_Of_Year']=df.index.dayofyear
    df['Month_Sin']=np.sin(2*np.pi*df['Month']/12);df['Month_Cos']=np.cos(2*np.pi*df['Month']/12)
    return df.replace([np.inf,-np.inf],np.nan)

with st.sidebar:
    st.header('Research inputs')
    model_file=st.file_uploader('Upload LWS_Hybrid_Research_Model.joblib',type=['joblib'])
    excel_file=st.file_uploader('Upload updated LWS workbook (.xlsx)',type=['xlsx'])
    st.warning('Only upload a joblib file you created and trust. Joblib files can execute code when loaded.')

if model_file is None or excel_file is None:
    st.info('Upload your trained research model and Excel workbook to begin. Files are processed in this app session.')
    st.stop()
try:
    package=joblib.load(io.BytesIO(model_file.getvalue()))
    if package.get('status')!='RESEARCH_ONLY':st.warning('Check model provenance and validation status.')
    raw=pd.read_excel(io.BytesIO(excel_file.getvalue()),sheet_name=package.get('source_sheet','Master Cleaned'),engine='openpyxl')
    df=prepare(raw)
    features=package['features'];models=package['models'];weights=np.asarray(package['weights'],dtype=float)
    components=package['components']
    if len(components)!=len(weights) or not np.isclose(weights.sum(),1):raise ValueError('Invalid ensemble weights')
    missing=[c for c in features if c not in df.columns]
    if missing:raise ValueError('Model feature mismatch: '+', '.join(missing[:12]))
except Exception as e:
    st.error('Unable to load compatible model/data: '+str(e));st.stop()

st.subheader('Forecast inputs')
st.caption('Select the date of the most recent observed LWS. This predicts the following calendar day, not a seven-day forecast.')
valid=df.index[df['Last_Observed_UF_Soda'].notna()]
if len(valid)==0:st.error('No observed LWS in the workbook.');st.stop()
date=st.selectbox('Observation date',options=list(valid[::-1]),format_func=lambda x:x.strftime('%d %b %Y'))
row=df.loc[[date],features].copy()
original_water=df.loc[date,'Wash Water']
if not np.isfinite(original_water) or original_water<=0:
    st.error('Selected date has no valid wash-water reading. Choose another date.');st.stop()
water=st.number_input('28A / source Wash Water (same units as workbook)',min_value=0.01,value=float(original_water),step=1.0)
row['Wash Water']=water
row['Water_to_Decanter_Soda']=water/row['Decanter Underflow Soda'].replace(0,np.nan)
row['Water_x_Decanter_Soda']=water*row['Decanter Underflow Soda']
row['Water_x_LWS']=water*row['Last_Observed_UF_Soda']
row['Water_to_LWS']=water/row['Last_Observed_UF_Soda'].replace(0,np.nan)

def predict(x):
    vals=[]
    for component in components:
        if component=='Persistence':vals.append(x['Last_Observed_UF_Soda'].to_numpy(dtype=float))
        else:vals.append(np.asarray(models[component].predict(x[features]),dtype=float))
    return np.column_stack(vals).dot(weights)

try:
    forecast=float(predict(row)[0])
except Exception as e:st.error('Prediction failed: '+str(e));st.stop()
col1,col2,col3=st.columns(3)
col1.metric('Next-day predicted LWS',f'{forecast:.2f}')
col2.metric('Current observed LWS',f"{df.loc[date,'Last_Observed_UF_Soda']:.2f}")
col3.metric('Forecast date',(date+pd.Timedelta(days=1)).strftime('%d %b %Y'))
if water!=original_water:st.info('Wash-water override is a conditional scenario. Lagged water and washer readings remain historical, so this is not a simulated physical process response.')

st.subheader('Wash-water what-if')
levels=[-20,-10,0,10,20]
rows=[]
for pct in levels:
    xx=row.copy();w=water*(1+pct/100)
    xx['Wash Water']=w
    xx['Water_to_Decanter_Soda']=w/xx['Decanter Underflow Soda'].replace(0,np.nan)
    xx['Water_x_Decanter_Soda']=w*xx['Decanter Underflow Soda']
    xx['Water_x_LWS']=w*xx['Last_Observed_UF_Soda']
    xx['Water_to_LWS']=w/xx['Last_Observed_UF_Soda'].replace(0,np.nan)
    rows.append({'Wash-water change (%)':pct,'Wash water':round(w,2),'Predicted LWS':round(float(predict(xx)[0]),3)})
sensitivity=pd.DataFrame(rows)
st.line_chart(sensitivity.set_index('Wash-water change (%)')['Predicted LWS'])
st.dataframe(sensitivity,use_container_width=True)
st.download_button('Download scenario CSV',sensitivity.to_csv(index=False).encode(),file_name='LWS_sensitivity.csv',mime='text/csv')

st.subheader('Historical LWS')
st.line_chart(df.loc[:date,'Last_Observed_UF_Soda'].tail(90))
st.warning('Research only: target is provisional; verify last operating washer, timing, wash-water units and out-of-range scenarios before using for operational decisions.')
