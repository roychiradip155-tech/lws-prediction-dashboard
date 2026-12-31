import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title='LWS Hybrid Forecast',layout='wide')
st.title('LWS Hybrid | Next-day forecast')
st.caption('Research-only. Model is trained automatically from the repository workbook; no uploads required.')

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


DATA_PATH=Path(__file__).parent/'LWS_Combined_Cleaned_ML_Dataset.xlsx'
if not DATA_PATH.exists():
    st.error('Dataset missing from deployment. Add LWS_Combined_Cleaned_ML_Dataset.xlsx to the app directory in your approved private repository.')
    st.stop()

@st.cache_resource(show_spinner='Training hybrid model from repository data...')
def train_model(path,mtime):
    raw=pd.read_excel(path,sheet_name='Master Cleaned',engine='openpyxl')
    df=prepare(raw)
    target='Last_Observed_UF_Soda'
    df['Next_Day_LWS']=df[target].shift(-1)
    features=[c for c in df.columns if c!='Next_Day_LWS' and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum()>0]
    data=df.dropna(subset=['Next_Day_LWS',target]).iloc[14:].copy()
    if len(data)<300:raise ValueError('Too few valid historical rows')
    n=len(data);i=int(n*.6);j=int(n*.8)
    train=data.iloc[:i];valid=data.iloc[i:j];test=data.iloc[j:]
    specs={
      'Random Forest':RandomForestRegressor(n_estimators=250,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1),
      'Extra Trees':ExtraTreesRegressor(n_estimators=250,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1),
      'Gradient Boosting':GradientBoostingRegressor(n_estimators=250,learning_rate=.04,max_depth=3,random_state=42)
    }
    models={};vp=[]
    for name,est in specs.items():
        m=Pipeline([('imputer',SimpleImputer(strategy='median')),('model',est)])
        m.fit(train[features],train['Next_Day_LWS'])
        models[name]=m;vp.append(m.predict(valid[features]))
    components=list(specs)+['Persistence']
    matrix=np.column_stack(vp+[valid[target].to_numpy()])
    best_mae=float('inf');best_weights=None
    for a in range(11):
      for b in range(11-a):
        for c in range(11-a-b):
          weights=np.array([a,b,c,10-a-b-c])/10.
          mae=mean_absolute_error(valid['Next_Day_LWS'],matrix.dot(weights))
          if mae<best_mae:best_mae=mae;best_weights=weights
    tv=data.iloc[:j]
    for name,m in models.items():m.fit(tv[features],tv['Next_Day_LWS'])
    test_matrix=np.column_stack([models[name].predict(test[features]) for name in specs]+[test[target].to_numpy()])
    preds=test_matrix.dot(best_weights)
    metrics={'MAE':mean_absolute_error(test['Next_Day_LWS'],preds),'R2':r2_score(test['Next_Day_LWS'],preds),
             'Persistence MAE':mean_absolute_error(test['Next_Day_LWS'],test[target])}
    return df,features,models,components,best_weights,metrics

try:
    df,features,models,components,weights,metrics=train_model(str(DATA_PATH),DATA_PATH.stat().st_mtime)
except Exception as e:
    st.error('Training failed: '+str(e));st.stop()

st.success('Hybrid trained automatically from repository workbook.')
c1,c2,c3=st.columns(3)
c1.metric('Holdout MAE',f"{metrics['MAE']:.3f}")
c2.metric('Holdout R²',f"{metrics['R2']:.3f}")
c3.metric('Persistence MAE',f"{metrics['Persistence MAE']:.3f}")
st.caption('Results may differ from your original Jupyter environment because dependencies and model components differ.')
valid_dates=df.index[df['Last_Observed_UF_Soda'].notna() & df['Wash Water'].notna()]
if not len(valid_dates):st.error('No usable observation date.');st.stop()
date=st.selectbox('Observation date',list(valid_dates[::-1]),format_func=lambda x:x.strftime('%d %b %Y'))
row=df.loc[[date],features].copy()
original=float(df.loc[date,'Wash Water'])
water=st.number_input('Wash Water (source workbook units)',min_value=0.01,value=max(.01,original),step=1.)

def adjust(x,w):
    x=x.copy();x['Wash Water']=w
    x['Water_to_Decanter_Soda']=w/x['Decanter Underflow Soda'].replace(0,np.nan)
    x['Water_x_Decanter_Soda']=w*x['Decanter Underflow Soda']
    x['Water_x_LWS']=w*x['Last_Observed_UF_Soda']
    x['Water_to_LWS']=w/x['Last_Observed_UF_Soda'].replace(0,np.nan)
    return x

def predict(x):
    cols=[]
    for name in components:
        if name=='Persistence':cols.append(x['Last_Observed_UF_Soda'].to_numpy())
        else:cols.append(models[name].predict(x[features]))
    return np.column_stack(cols).dot(weights)

forecast=float(predict(adjust(row,water))[0])
st.metric('Predicted LWS for '+(date+pd.Timedelta(days=1)).strftime('%d %b %Y'),f'{forecast:.2f}')
scenarios=[]
for pct in [-20,-10,0,10,20]:
    w=water*(1+pct/100)
    scenarios.append({'Wash-water change (%)':pct,'Wash Water':round(w,2),'Predicted LWS':round(float(predict(adjust(row,w))[0]),3)})
scenarios=pd.DataFrame(scenarios)
st.subheader('Conditional wash-water sensitivity')
st.line_chart(scenarios.set_index('Wash-water change (%)')['Predicted LWS'])
st.dataframe(scenarios,use_container_width=True)
st.download_button('Download sensitivity CSV',scenarios.to_csv(index=False),file_name='LWS_sensitivity.csv')
st.subheader('Recent observed LWS')
st.line_chart(df.loc[:date,'Last_Observed_UF_Soda'].tail(90))
st.warning('Research only. Last operating washer and target are provisional; scenarios are not causal predictions. Do not use for process control without validation.')
