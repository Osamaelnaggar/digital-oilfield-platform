# Complete Single-File Streamlit App (Fully Self-Contained)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title='Production Dashboard', page_icon='🛢️', layout='wide')

# -------------------------------------------------
# Synthetic demo data generator
# -------------------------------------------------
@st.cache_data
def generate_data():
    np.random.seed(42)
    n=50
    fields=['NORTH BLOCK','SOUTH BLOCK','WEST FLANK']
    hdr=pd.DataFrame({
        'well_id':[f'W{i:03d}' for i in range(1,n+1)],
        'field':np.random.choice(fields,n,p=[0.5,0.3,0.2]),
        'lat':np.random.uniform(29.0,29.8,n),
        'lon':np.random.uniform(-98.8,-98.0,n),
        'completion':np.random.choice(['HF','CS'],n,p=[0.75,0.25])
    })
    dates=pd.date_range('2022-01-01','2024-12-31',freq='MS')
    recs=[]
    for _,w in hdr.iterrows():
        qi=np.random.uniform(300,2000)
        Di=np.random.uniform(0.25,0.45)
        b=np.random.uniform(0.7,1.3)
        wc_i=np.random.uniform(0.15,0.45)
        start=np.random.randint(0,12)
        for i,dt in enumerate(dates):
            if i<start:
                continue
            t=i-start
            Di_m=Di/12
            oil=max((qi/(1+b*Di_m*t)**(1/b))*np.random.normal(1,0.07),0)
            wc=min(wc_i+0.005*t+np.random.normal(0,0.015),0.95)
            water=oil*wc/(1-wc+1e-6) if oil>0 else 0
            recs.append({
                'well_id':w['well_id'],
                'field':w['field'],
                'date':dt,
                'oil_stbd':round(oil,1),
                'water_stbd':round(max(water,0),1),
                'lat':w['lat'],
                'lon':w['lon']
            })
    df=pd.DataFrame(recs)
    df['date']=pd.to_datetime(df['date'])
    df['wor']=(df['water_stbd']/df['oil_stbd'].replace(0,np.nan)).fillna(0)
    df['cum_oil']=df.groupby('well_id')['oil_stbd'].transform(lambda x:x.cumsum()*30.44/1000)
    df['alert']=(df['oil_stbd']<80)|(df['wor']>5)
    return df

# -------------------------------------------------
# Load source
# -------------------------------------------------
st.title('Production Dashboard + CSV Analysis Workbench')

with st.sidebar:
    source=st.radio('Data Source',['Synthetic Demo Data','Upload CSV File'])

prod=generate_data()

if source=='Upload CSV File':
    up=st.sidebar.file_uploader('Upload CSV',type=['csv'])
    if up is not None:
        prod=pd.read_csv(up)
        for c in ['date','Date','DATE','production_date']:
            if c in prod.columns:
                prod[c]=pd.to_datetime(prod[c],errors='coerce')
                if c!='date':
                    prod['date']=prod[c]
        if 'oil_stbd' in prod.columns and 'water_stbd' in prod.columns and 'wor' not in prod.columns:
            prod['wor']=(prod['water_stbd']/prod['oil_stbd'].replace(0,np.nan)).fillna(0)
        if 'cum_oil' not in prod.columns and 'well_id' in prod.columns and 'oil_stbd' in prod.columns:
            prod['cum_oil']=prod.groupby('well_id')['oil_stbd'].transform(lambda x:x.cumsum()*30.44/1000)
        if 'alert' not in prod.columns:
            prod['alert']=False
        st.sidebar.success(f'Loaded {len(prod):,} rows')

# -------------------------------------------------
# Filters
# -------------------------------------------------
with st.sidebar:
    st.markdown('## Filters')
    if 'field' in prod.columns:
        fields=st.multiselect('Fields',sorted(prod.field.dropna().unique()),default=sorted(prod.field.dropna().unique()))
    else:
        fields=[]

    base=prod.copy()
    if 'field' in prod.columns and fields:
        base=base[base.field.isin(fields)]

    if 'well_id' in base.columns:
        wells=st.multiselect('Wells',sorted(base.well_id.unique()),default=sorted(base.well_id.unique())[:15])
    else:
        wells=[]

    if 'date' in prod.columns:
        dr=st.date_input('Date Range',[prod.date.min().date(),prod.date.max().date()])
    else:
        dr=None

    min_rate=st.slider('Min Rate',0,500,0,25)
    alerts_only=st.checkbox('Alerts Only')

# -------------------------------------------------
# Apply filters
# -------------------------------------------------
df=prod.copy()
if 'well_id' in df.columns and wells:
    df=df[df.well_id.isin(wells)]
if 'date' in df.columns and dr:
    df=df[(df.date>=pd.Timestamp(dr[0]))&(df.date<=pd.Timestamp(dr[1]))]
if 'oil_stbd' in df.columns:
    df=df[df.oil_stbd>=min_rate]
if alerts_only and 'alert' in df.columns:
    df=df[df.alert]

if len(df)==0:
    st.warning('No rows after filters')
    st.stop()

# -------------------------------------------------
# KPI Row
# -------------------------------------------------
latest=df.groupby('well_id').last() if 'well_id' in df.columns else df
c1,c2,c3,c4,c5=st.columns(5)
c1.metric('Rows',f'{len(df):,}')
c2.metric('Active Wells',str((latest['oil_stbd']>50).sum()) if 'oil_stbd' in latest.columns else 'N/A')
c3.metric('Avg Oil',f"{latest['oil_stbd'].mean():.0f}" if 'oil_stbd' in latest.columns else 'N/A')
c4.metric('Alerts',str(df['alert'].sum()) if 'alert' in df.columns else 'N/A')
c5.metric('Avg Cum Oil',f"{latest['cum_oil'].mean():.0f}" if 'cum_oil' in latest.columns else 'N/A')

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab1,tab2,tab3,tab4=st.tabs(['Rates','Analytics','Map','CSV Analysis'])

with tab1:
    if {'date','oil_stbd','well_id'}.issubset(df.columns):
        fig=px.line(df,x='date',y='oil_stbd',color='well_id',title='Monthly Oil Rates')
        st.plotly_chart(fig,use_container_width=True)
    else:
        st.info('Required columns missing for rate plot')

with tab2:
    num_cols=df.select_dtypes(include=np.number).columns.tolist()
    if 'cum_oil' in df.columns and 'well_id' in df.columns:
        eur=df.groupby('well_id').last()['cum_oil'].reset_index()
        fig2=px.histogram(eur,x='cum_oil',nbins=20,title='EUR Distribution')
        st.plotly_chart(fig2,use_container_width=True)
    if len(num_cols)>=2:
        corr=df[num_cols].corr()
        figc=px.imshow(corr,text_auto=True,title='Correlation Matrix')
        st.plotly_chart(figc,use_container_width=True)

with tab3:
    if {'lat','lon'}.issubset(df.columns):
        wl=df.groupby('well_id').last().reset_index() if 'well_id' in df.columns else df
        figm=px.scatter_map(
            wl,
            lat='lat',lon='lon',
            size='oil_stbd' if 'oil_stbd' in wl.columns else None,
            color='cum_oil' if 'cum_oil' in wl.columns else None,
            hover_name='well_id' if 'well_id' in wl.columns else None,
            zoom=8
        )
        st.plotly_chart(figm,use_container_width=True)
    else:
        st.info('No map coordinates found')

with tab4:
    st.subheader('Interactive CSV Analysis')
    st.dataframe(df.head(20),use_container_width=True)
    st.write(f'Rows: {df.shape[0]:,}')
    st.write(f'Columns: {df.shape[1]}')

    miss=df.isnull().sum().reset_index()
    miss.columns=['Column','Missing']
    miss=miss[miss.Missing>0]
    if len(miss)>0:
        figmiss=px.bar(miss,x='Column',y='Missing',title='Missing Values')
        st.plotly_chart(figmiss,use_container_width=True)

    num_cols=df.select_dtypes(include=np.number).columns.tolist()
    if len(num_cols)>0:
        st.dataframe(df[num_cols].describe(),use_container_width=True)

        y_col=st.selectbox('Y Variable',num_cols)
        x_col=st.selectbox('X Variable',df.columns.tolist())
        figxy=px.line(df,x=x_col,y=y_col,title=f'{y_col} vs {x_col}')
        st.plotly_chart(figxy,use_container_width=True)

        dist_col=st.selectbox('Distribution Variable',num_cols,index=min(1,len(num_cols)-1))
        figd=px.histogram(df,x=dist_col,nbins=30,marginal='box')
        st.plotly_chart(figd,use_container_width=True)

# -------------------------------------------------
# Download
# -------------------------------------------------
csv=df.to_csv(index=False).encode()
st.sidebar.download_button('Download Filtered Data',csv,'production.csv')

# To run: streamlit run app.py