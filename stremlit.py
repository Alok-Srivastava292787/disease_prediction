import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from disease_base import  (
    load_and_preprocess_data,
    audit_data,
    add_clinical_features, 
    generate_risk_profile,
    build_risk_chart,
    plot_risk_profile,
    plot_biomarker_distributions,
    plot_risk_matrix,
    plot_field_map,
    prepare_modeling_data,
    preprocessor,
    benchmark_models,
    holdout_evaluation,
    calibration_analysis,
    plot_calibration_curve,
    threshold_analysis,
    explain_model,
    explain_model_1,
    explain_model_2,
    counterfact
)



# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(layout="wide")
st.title("📊 Pharma Risk Profile Dashboard")



if "data_loaded" not in st.session_state:
#    np.random.seed(42)
    df = load_and_preprocess_data()
    df = audit_data(df)
    class_balance = (
        df["disease"]
        .value_counts()
        .rename_axis("disease")
        .reset_index(name="rows")
    )
    df_fe = add_clinical_features(df)
    st.session_state.risk_profile = generate_risk_profile(df_fe)
    st.session_state.df_fe = df_fe


    risk_profile = st.session_state.risk_profile
    df_fe = st.session_state.df_fe
    modeling_data = prepare_modeling_data(df_fe)
    X_train, X_test, y_train, y_test, numeric_features, categorical_features = modeling_data
    preprocessor_da = preprocessor(numeric_features, categorical_features)
    benchmrk = benchmark_models(X_train, y_train,preprocessor_da)
    fig, benchmark, models = benchmrk 
    holdout_metrics = holdout_evaluation(benchmark, models, X_train, y_train, X_test, y_test,preprocessor_da)
    fig_hold, best_name, test_proba, best_model, test_pred, cm, holdout_metrics = holdout_metrics
    calibrated_comparison = calibration_analysis(benchmark, models, X_train, y_train, X_test, y_test, test_proba,preprocessor_da)
    calibrated_model, calibrated_proba, calibration_compare = calibrated_comparison
    
    col1,col2,col3,col4 = st.columns([1,1,1,1])
    with col1:
        col1.metric("Total Rows",f"{df.shape[0]:,}")
    with col2:
        col2.metric("Duplicate in data",f"{df.duplicated().sum():,}")
    with col3:
        col3.metric("Disease yes :", f"{class_balance['rows'][0]}")
    with col4:
        col4.metric("Disease No :", f"{class_balance['rows'][1]}")

    tab1, tab2, tab3,tab4 = st.tabs(["data summary", "Observation","Analytical model", "Analytics report"],width="stretch")
    
    with tab1:
        col1,col2 = st.columns([1,1])
        with col1:
            col1.header("Base table", text_alignment="center")
            col1.dataframe(df, height=300)
#            col1.table(df, border=True, width="content", height="content")
        with col2:
            col2.header("Audited data",text_alignment="center")
            col2.dataframe(df_fe, height=300)
#            col2.table(df_fe).select_slider


    with tab2:
        col1,col2 = st.columns([1,1])
        with col1: 
            fig1=plot_risk_profile(risk_profile,df_fe)
            st.pyplot(fig1)
        with col2:
#            col2.metric("Disease %",f"{df_fe['disease_flag'].mean():.2%}" )
            fig2=plot_biomarker_distributions(df_fe)
#            st.plotly_chart(fig2,width="stretch")
            st.pyplot(fig2)
        col3,col4 = st.columns([1,1])
        with col3:
            fig4 = plot_field_map(df_fe)
            st.pyplot(fig4)
        with col4:
            fig3=plot_risk_matrix(df_fe)
            st.pyplot(fig3)


    with tab3:
#        if st.button("Run Plots"):
#    st.pyplot(fig1)

        col1,col2=st.columns([1,1])
        with col1:
            fig4_1 = fig # form benchmark modles
            st.pyplot(fig4_1)
        with col2:
            st.pyplot(fig_hold)
        col3,col4=st.columns([1,1])
        with col3:
            fig5 = plot_calibration_curve(y_test, test_proba, calibrated_proba, calibration_compare)
            st.pyplot(fig5)
        with col4:
            fig6 = threshold_analysis(calibrated_proba, y_test)
            st.pyplot(fig6)
    with tab4:
        col1,col2 = st.columns([1,1])
        with col1:
            fig7 = explain_model(best_model, X_test, y_test)
            st.pyplot(fig7)
        with col2:
            fig8 = explain_model_1(best_model, X_train, y_train, X_test,preprocessor_da)
            st.pyplot(fig8)

        col3,col4=st.columns([1,1])
        with col3:
            fig9 = explain_model_2(best_model, X_train, y_train, X_test,preprocessor_da)
            st.pyplot(fig9)
        with col4:
            fig10 = counterfact(df, X_train,y_train,X_test,y_test, models, benchmark,preprocessor_da,calibrated_model)
            st.pyplot(fig10)


# ----------------------------
# Layout
# ----------------------------
# col1, col2 = st.columns([3, 1])
# 
# with col1:
# #    fig = go.Figure()
#     fig = build_risk_chart(
#         risk_profile,
#         df_fe
#     )
# #        min_n,
# #        top_n,
# #        sort_order
# #    )
#     st.plotly_chart(fig, use_container_width=True)
# 
# with col2:
#     st.subheader("📈 Summary")
# 
#     st.metric(
#         "Baseline Risk",
#         f"{df_fe['disease_flag'].mean():.2%}"
#     )
# 
#     st.metric(
#         "Total Groups",
#         len(risk_profile)
#     )
# 
#     st.metric(
#         "Filtered Groups",
#         len(risk_profile[risk_profile["n"] >= 48]) #min_n])
#     )
# 
# # ----------------------------
# # Data Table (explorable)
# # ----------------------------
# st.subheader("🔎 Underlying Data")
# 
# st.dataframe(
#     risk_profile.sort_values("risk_rate", ascending=False),
#     use_container_width=True
# )
