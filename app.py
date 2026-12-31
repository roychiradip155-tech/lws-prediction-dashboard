from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title='LWS Hybrid Prediction', layout='wide')
st.title('LWS Hybrid | Manual Next-Day Prediction')
st.caption('Enter decanter, eight washer underflow soda values and wash water. Historical data is read from the approved deployment environment, not uploaded in the dashboard.')
PATH = Path(__file__).resolve().parent / 'LWS_Combined_Cleaned_ML_Dataset.xlsx'
WASHERS = ['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth']
DEC = 'Decanter Underflow Soda'
UF = [w+' Wash Underflow Soda' for w in WASHERS]
OF = [w+' Wash Overflow Soda' for w in WASHERS]
WATER = 'Wash Water'
TARGET = 'Last_Observed_UF_Soda'
RAW_COLS = [DEC]+UF+OF+[WATER,TARGET]

@st.cache_data(show_spinner=False)
def load_data(path, stamp):
    d = pd.read_excel(path, sheet_name='Master Cleaned', engine='openpyxl')
    if any(c not in d.columns for c in ['Date']+RAW_COLS):
        raise ValueError('The workbook must contain the Master Cleaned sheet with the original soda and wash-water columns.')
    d['Date'] = pd.to_datetime(d['Date'], errors='coerce').dt.normalize()
    d = d.dropna(subset=['Date']).sort_values('Date').drop_duplicates('Date',keep='last')
    for c in RAW_COLS: d[c] = pd.to_numeric(d[c],errors='coerce')
    for c in [DEC]+UF+OF+[WATER]: d.loc[d[c]<=0,c] = np.nan
    d.loc[d[TARGET]<=0,TARGET] = np.nan
    return d

def engineer(raw):
    d = raw.copy().set_index('Date').sort_index()
    d = d.reindex(pd.date_range(d.index.min(),d.index.max(),freq='D'))
    d.index.name='Date'
    for lag in [1,2,3,5,7,10,14]: d['LWS_Lag_'+str(lag)] = d[TARGET].shift(lag)
    for n in [3,5,7,14]:
        d['LWS_Rolling_Mean_'+str(n)] = d[TARGET].rolling(n,min_periods=n).mean()
        d['LWS_Rolling_Std_'+str(n)] = d[TARGET].rolling(n,min_periods=n).std()
    for lag in [1,3,7]: d['LWS_Change_'+str(lag)+'D'] = d[TARGET]-d[TARGET].shift(lag)
    d['LWS_Trend_3D'] = d[TARGET]-d['LWS_Rolling_Mean_3']
    for c in [DEC]+UF+OF:
        for lag in [1,2,3,5,7]: d[c+'_Lag_'+str(lag)] = d[c].shift(lag)
        for lag in [1,3]: d[c+'_Change_'+str(lag)+'D'] = d[c]-d[c].shift(lag)
        d[c+'_Rolling_3D'] = d[c].rolling(3,min_periods=3).mean()
    prev=DEC
    for i,c in enumerate(UF):
        d['Soda_Reduction_Stage_'+str(i+1)] = d[prev]-d[c]
        prev=c
    d['Overall_Soda_Reduction'] = d[DEC]-d[UF[-1]]
    d['Overall_Soda_Reduction_Ratio'] = d['Overall_Soda_Reduction']/d[DEC]
    for lag in [1,2,3,4,5,6,7,10,14]: d['Wash_Water_Lag_'+str(lag)] = d[WATER].shift(lag)
    for n in [3,5,7,14]: d['Wash_Water_Rolling_'+str(n)] = d[WATER].rolling(n,min_periods=n).mean()
    for lag in [1,3,7]: d['Wash_Water_Change_'+str(lag)+'D'] = d[WATER]-d[WATER].shift(lag)
    d['Water_to_Decanter_Soda'] = d[WATER]/d[DEC]
    d['Water_x_Decanter_Soda'] = d[WATER]*d[DEC]
    d['Water_x_LWS'] = d[WATER]*d[TARGET]
    d['Water_to_LWS'] = d[WATER]/d[TARGET]
    d['Month'] = d.index.month
    d['Day_Of_Year'] = d.index.dayofyear
    d['Month_Sin'] = np.sin(2*np.pi*d['Month']/12)
    d['Month_Cos'] = np.cos(2*np.pi*d['Month']/12)
    return d.replace([np.inf,-np.inf],np.nan)

@st.cache_resource(show_spinner='Training hybrid model using historical workbook...')
def train(path, stamp):
    raw=load_data(path,stamp)
    d=engineer(raw)
    d['Next_Day_LWS']=d[TARGET].shift(-1)
    features=[c for c in d.columns if c!='Next_Day_LWS' and pd.api.types.is_numeric_dtype(d[c]) and d[c].notna().any()]
    data=d.dropna(subset=[TARGET,'Next_Day_LWS']).iloc[14:].copy()
    if len(data)<300: raise ValueError('Insufficient training history')
    n=len(data);i=int(.6*n);j=int(.8*n)
    tr,va,te=data.iloc[:i],data.iloc[i:j],data.iloc[j:]
    specs={
        'Random Forest':RandomForestRegressor(n_estimators=250,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1),
        'Extra Trees':ExtraTreesRegressor(n_estimators=250,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1),
        'Gradient Boosting':GradientBoostingRegressor(n_estimators=250,learning_rate=.04,max_depth=3,random_state=42)
    }
    models={}; predictions=[]
    for name,est in specs.items():
        m=Pipeline([('imputer',SimpleImputer(strategy='median')),('model',est)])
        m.fit(tr[features],tr['Next_Day_LWS'])
        models[name]=m
        predictions.append(m.predict(va[features]))
    components=list(specs)+['Persistence']
    matrix=np.column_stack(predictions+[va[TARGET].to_numpy()])
    best_mae=np.inf;weights=None
    for a in range(11):
        for b in range(11-a):
            for c in range(11-a-b):
                w=np.array([a,b,c,10-a-b-c])/10.
                mae=mean_absolute_error(va['Next_Day_LWS'],matrix.dot(w))
                if mae<best_mae:best_mae=mae;weights=w
    for m in models.values():m.fit(data.iloc[:j][features],data.iloc[:j]['Next_Day_LWS'])
    test_matrix=np.column_stack([models[name].predict(te[features]) for name in specs]+[te[TARGET].to_numpy()])
    pred=test_matrix.dot(weights)
    metrics={'MAE':mean_absolute_error(te['Next_Day_LWS'],pred),
             'RMSE':np.sqrt(mean_squared_error(te['Next_Day_LWS'],pred)),
             'R2':r2_score(te['Next_Day_LWS'],pred),
             'Persistence MAE':mean_absolute_error(te['Next_Day_LWS'],te[TARGET])}
    return raw,features,models,components,weights,metrics

if not PATH.exists():
    st.error('Missing LWS_Combined_Cleaned_ML_Dataset.xlsx alongside app.py. Add it only to an IT-approved private deployment environment.')
    st.stop()
try:
    raw,features,models,components,weights,metrics=train(str(PATH),PATH.stat().st_mtime)
except Exception as e:
    st.error('Historical model training failed: '+str(e));st.stop()

c1,c2,c3=st.columns(3)
c1.metric('Holdout MAE',f"{metrics['MAE']:.3f}")
c2.metric('Holdout R²',f"{metrics['R2']:.3f}")
c3.metric('Persistence MAE',f"{metrics['Persistence MAE']:.3f}")
st.caption('Model is retrained in the deployment environment. Results can differ from your original Jupyter run.')

latest=raw['Date'].max().normalize()
lastrow=raw.loc[raw['Date']==latest].iloc[-1]
st.subheader('Enter current readings')
with st.form('inputs'):
    day=st.date_input('Observation date',value=latest.date(),min_value=raw['Date'].min().date())
    cols=st.columns(3)
    inputs={}
    for i,c in enumerate([DEC]+UF+[WATER]):
        default=float(lastrow[c]) if pd.notna(lastrow[c]) else 0.0
        inputs[c]=cols[i%3].number_input(c,min_value=0.,value=max(0.,default),step=1.,format='%.2f')
    current_default=float(lastrow[TARGET]) if pd.notna(lastrow[TARGET]) else 0.0
    current=st.number_input('Today observed LWS (optional, 0 uses latest previous observed LWS)',min_value=0.,value=max(0.,current_default),step=1.,format='%.2f')
    submitted=st.form_submit_button('Predict next-day LWS',type='primary')
if not submitted:st.info('Enter the soda and wash-water readings, then select Predict next-day LWS.');st.stop()
if inputs[DEC]<=0 or inputs[WATER]<=0:
    st.error('Decanter soda and wash water must be positive. Use zero for an unavailable washer reading.');st.stop()

day=pd.Timestamp(day)
work=raw.loc[raw['Date']<=day].copy()
if day not in set(work['Date']):
    work=pd.concat([work,pd.DataFrame([{'Date':day}])],ignore_index=True)
for c,value in inputs.items():
    work.loc[work['Date']==day,c]=value if value>0 else np.nan
if current>0:
    work.loc[work['Date']==day,TARGET]=current
else:
    earlier=work.loc[work['Date']<day,['Date',TARGET]].dropna().sort_values('Date')
    if earlier.empty:st.error('No previous LWS available for the persistence component.');st.stop()
    work.loc[work['Date']==day,TARGET]=float(earlier.iloc[-1][TARGET])
    st.warning('Current-day LWS unavailable: using the most recent prior observed LWS as a proxy.')

def predict(water):
    scenario=work.copy()
    scenario.loc[scenario['Date']==day,WATER]=water
    x=engineer(scenario).loc[[day],features]
    outputs=[]
    for name in components:
        outputs.append(x[TARGET].to_numpy(dtype=float) if name=='Persistence' else models[name].predict(x))
    return float(np.column_stack(outputs).dot(weights)[0])

try:
    baseline=predict(inputs[WATER])
    st.metric('Predicted LWS on '+(day+pd.Timedelta(days=1)).strftime('%d %b %Y'),f'{baseline:.2f}')
    scenarios=[]
    for pct in [-20,-10,0,10,20]:
        water=inputs[WATER]*(1+pct/100)
        result=predict(water)
        scenarios.append({'Wash-water change (%)':pct,'Wash Water':round(water,2),'Predicted LWS':round(result,3),'Change vs baseline':round(result-baseline,3)})
    sensitivity=pd.DataFrame(scenarios)
    st.subheader('Wash-water sensitivity')
    st.line_chart(sensitivity.set_index('Wash-water change (%)')['Predicted LWS'])
    st.dataframe(sensitivity,use_container_width=True)
    st.download_button('Download sensitivity CSV',sensitivity.to_csv(index=False),file_name='LWS_sensitivity.csv',mime='text/csv')
except Exception as e:
    st.error('Prediction failed: '+str(e))
st.warning('Research only. Washer routing and provisional LWS target must be verified. Wash-water scenarios are model responses, not guaranteed causal effects.')
