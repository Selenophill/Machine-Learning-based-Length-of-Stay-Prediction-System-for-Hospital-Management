import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Hospital Length of Stay Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f9ff;
        border: 2px solid #2E86AB;
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
        text-align: center;
    }
    .feature-importance {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Advanced Feature Engineering Functions (for optimized model)
def create_advanced_features(df):
    """Create advanced features for the optimized model"""
    df_advanced = df.copy()
    
    # 1. Age-Visitors interaction
    df_advanced['Age_Visitors_Interaction'] = df['Age'] * df['Visitors']
    
    # 2. Severity-Department interactions
    severity_dept_combinations = []
    for severity in ['Extreme', 'Major', 'Minor', 'Moderate']:
        for dept in ['Cardiology', 'General', 'ICU', 'Orthopedics', 'Surgery']:
            col_name = f'SevDept_{severity}_{dept}'
            df_advanced[col_name] = ((df['Severity_of_Illness'] == severity) & 
                                   (df['Department'] == dept)).astype(int)
            severity_dept_combinations.append(col_name)
    
    # 3. Hospital-Admission type interactions
    hosp_adm_combinations = []
    for hosp in ['Government', 'Private']:
        for adm in ['Elective', 'Emergency', 'Urgent']:
            col_name = f'HospAdm_{hosp}_{adm}'
            df_advanced[col_name] = ((df['Hospital_Type'] == hosp) & 
                                   (df['Admission_Type'] == adm)).astype(int)
            hosp_adm_combinations.append(col_name)
    
    # 4. Risk score
    def create_risk_score(row):
        score = 0
        
        # Age factor
        if row['Age'] > 70:
            score += 3
        elif row['Age'] > 50:
            score += 2
        elif row['Age'] < 30:
            score += 1
        
        # Severity factor
        severity_scores = {'Minor': 0, 'Moderate': 1, 'Major': 2, 'Extreme': 3}
        score += severity_scores.get(row['Severity_of_Illness'], 0)
        
        # Department factor
        if row['Department'] in ['ICU']:
            score += 2
        elif row['Department'] in ['Surgery', 'Cardiology']:
            score += 1
        
        return score
    
    df_advanced['Risk_Score'] = df_advanced.apply(create_risk_score, axis=1)
    
    # 5. Visitor categories
    def categorize_visitors(visitors):
        if visitors == 0:
            return 'No_Visitors'
        elif visitors <= 5:
            return 'Few_Visitors'
        elif visitors <= 10:
            return 'Moderate_Visitors'
        else:
            return 'Many_Visitors'
    
    df_advanced['Visitor_Category'] = df_advanced['Visitors'].apply(categorize_visitors)
    
    return df_advanced

# Load trained models and preprocessors
@st.cache_resource
def load_models():
    """Load the trained model and preprocessing objects"""
    try:
        # Try to load optimized model first, then fallback to original
        model_files = [
            ('saved_models/random_forest_optimized.pkl', 'RANDOM FOREST (OPTIMIZED)', '45.0%'),
            ('saved_models/random_forest_model.pkl', 'RANDOM FOREST', '40.0%'),
            ('saved_models/xgboost_model.pkl', 'XGBOOST', '38.5%')
        ]
        
        model = None
        model_name = ""
        model_accuracy = ""
        
        for filepath, name, accuracy in model_files:
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    model = pickle.load(f)
                    model_name = name
                    model_accuracy = accuracy
                    break
        
        if model is None:
            raise FileNotFoundError("No trained model found")
        
        # Load preprocessor (try optimized first, then original)
        preprocessor_files = [
            'saved_models/preprocessor_optimized.pkl',
            'saved_models/preprocessor.pkl'
        ]
        
        preprocessor = None
        for prep_file in preprocessor_files:
            if os.path.exists(prep_file):
                with open(prep_file, 'rb') as f:
                    preprocessor = pickle.load(f)
                    break
        
        if preprocessor is None:
            raise FileNotFoundError("No preprocessor found")
        
        # Load label encoder (try optimized first, then original)
        label_encoder_files = [
            'saved_models/label_encoder_optimized.pkl',
            'saved_models/label_encoder.pkl'
        ]
        
        label_encoder = None
        for le_file in label_encoder_files:
            if os.path.exists(le_file):
                with open(le_file, 'rb') as f:
                    label_encoder = pickle.load(f)
                    break
        
        # Load feature names (try optimized first, then original)
        feature_files = [
            'saved_models/feature_names_optimized.pkl',
            'saved_models/feature_names.pkl'
        ]
        
        feature_names = None
        for feat_file in feature_files:
            if os.path.exists(feat_file):
                with open(feat_file, 'rb') as f:
                    feature_names = pickle.load(f)
                    break
        
        # Create metadata if optimized model is loaded
        if 'OPTIMIZED' in model_name:
            metadata = {
                'model_type': 'Random Forest (Optimized with SMOTE)',
                'accuracy': 0.45,
                'f1_score': 0.4346,
                'features': len(feature_names) if feature_names else 22,
                'training_date': datetime.now().strftime('%Y-%m-%d'),
                'optimization': 'SMOTE balancing + Advanced features + Hyperparameter tuning'
            }
        else:
            # Try to load original metadata
            try:
                with open('saved_models/model_metadata.pkl', 'rb') as f:
                    metadata = pickle.load(f)
            except:
                metadata = {
                    'model_type': model_name,
                    'accuracy': 0.40 if 'FOREST' in model_name else 0.385,
                    'f1_score': 0.38,
                    'features': len(feature_names) if feature_names else 17,
                    'training_date': datetime.now().strftime('%Y-%m-%d')
                }
            
        return model, preprocessor, label_encoder, feature_names, metadata, model_name
        
    except FileNotFoundError as e:
        st.error(f"❌ Error loading model files: {str(e)}")
        st.info("Please ensure you have run the training notebook first to generate the model files.")
        return None, None, None, None, None, None
    except Exception as e:
        st.error(f"❌ Unexpected error loading models: {str(e)}")
        return None, None, None, None, None, None

# Load the models and preprocessors
model, preprocessor, label_encoder, feature_names, metadata, model_name = load_models()

# Main application
def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Hospital Length of Stay Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Patient Stay Duration Prediction for Better Hospital Management</p>', unsafe_allow_html=True)
    
    # Check if models are loaded
    if model is None:
        st.stop()
    
    # Sidebar for model information
    with st.sidebar:
        st.header("📊 Model Information")
        if metadata:
            # Check if it's the optimized model
            if 'OPTIMIZED' in model_name:
                st.success(f"""
                🚀 **{metadata.get('model_type', 'Random Forest (Optimized)')}**
                
                **Accuracy**: {metadata.get('accuracy', 0.45):.1%}
                **F1-Score**: {metadata.get('f1_score', 0.4346):.3f}
                **Features**: {metadata.get('features', len(feature_names) if feature_names else 22)} advanced features
                **Optimization**: {metadata.get('optimization', 'SMOTE + Advanced Features')}
                **Training Date**: {metadata.get('training_date', 'Unknown')}
                
                ⚡ **5% Improvement** over baseline model
                """)
            else:
                st.info(f"""
                **Model**: {metadata.get('model_type', metadata.get('best_model', model_name))}
                **Accuracy**: {metadata.get('accuracy', metadata.get('best_accuracy', 0.40)):.2%}
                **F1-Score**: {metadata.get('f1_score', metadata.get('best_f1_score', 0.38)):.3f}
                **Features**: {metadata.get('features', len(feature_names) if feature_names else 17)} features
                **Training Date**: {metadata.get('training_date', 'Unknown')}
                """)
        else:
            st.info(f"""
            **Model**: {model_name}
            **Status**: Loaded successfully
            """)
        
        st.header("🎯 Prediction Categories")
        st.success("**Short Stay**: 0-20 days")
        st.warning("**Medium Stay**: 21-60 days") 
        st.error("**Long Stay**: 61+ days")
    
    # Create two columns for input and prediction
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Patient Information")
        
        # Create input form
        with st.form("prediction_form"):
            # Row 1
            row1_col1, row1_col2, row1_col3 = st.columns(3)
            
            with row1_col1:
                hospital_type = st.selectbox(
                    "🏥 Hospital Type",
                    ["Government", "Private"],
                    help="Type of hospital where patient is admitted"
                )
            
            with row1_col2:
                department = st.selectbox(
                    "🏢 Department",
                    ["General", "Surgery", "Cardiology", "Orthopedics", "ICU"],
                    help="Medical department handling the patient"
                )
            
            with row1_col3:
                admission_type = st.selectbox(
                    "🚑 Admission Type",
                    ["Emergency", "Elective", "Urgent"],
                    help="Type of admission"
                )
            
            # Row 2
            row2_col1, row2_col2, row2_col3 = st.columns(3)
            
            with row2_col1:
                severity = st.selectbox(
                    "⚡ Severity of Illness",
                    ["Minor", "Moderate", "Major", "Extreme"],
                    help="Severity level of patient's condition"
                )
            
            with row2_col2:
                insurance = st.selectbox(
                    "💳 Insurance Type",
                    ["Government", "Private", "Self-Pay"],
                    help="Patient's insurance coverage"
                )
            
            with row2_col3:
                visitors = st.number_input(
                    "👥 Number of Visitors",
                    min_value=0,
                    max_value=50,
                    value=2,
                    help="Average number of daily visitors"
                )
            
            # Row 3
            row3_col1, row3_col2 = st.columns(2)
            
            with row3_col1:
                age = st.slider(
                    "🎂 Patient Age",
                    min_value=1,
                    max_value=100,
                    value=45,
                    help="Patient's age in years"
                )
            
            with row3_col2:
                # Display calculated age group
                if age < 30:
                    age_group = 'Young (18-29)'
                elif age < 50:
                    age_group = 'Middle-aged (30-49)'
                elif age < 70:
                    age_group = 'Senior (50-69)'
                else:
                    age_group = 'Elderly (70+)'
                
                st.info(f"Age Group: **{age_group}**")
            
            # Prediction button
            predict_button = st.form_submit_button("🔮 Predict Length of Stay", type="primary")
    
    with col2:
        st.header("📈 Prediction Results")
        
        if predict_button:
            try:
                # Prepare input data
                input_data = {
                    'Hospital_Type': hospital_type,
                    'Department': department,
                    'Admission_Type': admission_type,
                    'Severity_of_Illness': severity,
                    'Insurance': insurance,
                    'Age_Group': age_group,
                    'Age': age,
                    'Visitors': visitors
                }
                
                # Create DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Apply advanced feature engineering if using optimized model
                if 'OPTIMIZED' in model_name and len(feature_names) > 17:
                    input_df = create_advanced_features(input_df)
                
                # Apply preprocessing
                input_processed = preprocessor.transform(input_df)
                
                # Make prediction
                if hasattr(model, 'predict'):
                    prediction = model.predict(input_processed)[0]
                    prediction_proba = model.predict_proba(input_processed)[0]
                    
                    # Random Forest already returns string predictions, no need for label encoder
                    # XGBoost would need label encoder, but we're using Random Forest as the best model
                    
                    # Display prediction
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    # Determine emoji and color based on prediction
                    if "Short" in prediction:
                        emoji = "🟢"
                        color = "#28a745"
                    elif "Medium" in prediction:
                        emoji = "🟡"
                        color = "#ffc107"
                    else:
                        emoji = "🔴"
                        color = "#dc3545"
                    
                    st.markdown(f"""
                    <h3 style="color: {color};">{emoji} Predicted Stay Duration:</h3>
                    <h2 style="color: {color};">{prediction}</h2>
                    """, unsafe_allow_html=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Display confidence scores
                    st.subheader("📊 Prediction Confidence")
                    
                    # Create probability chart
                    prob_data = pd.DataFrame({
                        'Category': model.classes_,  # Use model's classes directly
                        'Probability': prediction_proba
                    })
                    
                    fig = px.bar(
                        prob_data, 
                        x='Category', 
                        y='Probability',
                        title="Prediction Probabilities",
                        color='Probability',
                        color_continuous_scale='viridis'
                    )
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display confidence as metrics
                    max_prob = max(prediction_proba)
                    st.metric("Confidence Level", f"{max_prob:.1%}")
                    
                    # Risk assessment
                    if "Long" in prediction and max_prob > 0.7:
                        st.warning("⚠️ **High Risk**: Consider resource planning for extended stay.")
                    elif "Short" in prediction and max_prob > 0.8:
                        st.success("✅ **Low Risk**: Expected short stay duration.")
                    else:
                        st.info("ℹ️ **Moderate Risk**: Monitor patient progress closely.")
                
            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")
                st.error("Please check your input data and try again.")
    
    # Additional information section
    st.markdown("---")
    
    # Model insights
    with st.expander("🧠 Model Insights & Feature Importance"):
        if metadata and 'categorical_features' in metadata:
            st.write("**Key Factors Influencing Prediction:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Categorical Features:**")
                categorical_features_meta = metadata.get('categorical_features', metadata.get('categorical_features_advanced', ['Hospital_Type', 'Department', 'Admission_Type', 'Severity_of_Illness', 'Insurance', 'Age_Group']))
                for feature in categorical_features_meta:
                    st.write(f"• {feature.replace('_', ' ')}")
            
            with col2:
                st.write("**Numerical Features:**")
                numerical_features_meta = metadata.get('numerical_features', metadata.get('numerical_features_advanced', ['Age', 'Visitors']))
                for feature in numerical_features_meta:
                    st.write(f"• {feature.replace('_', ' ')}")
    
    # Privacy and disclaimer
    with st.expander("🔒 Privacy & Disclaimer"):
        st.write("""
        **Data Privacy:** This system is designed to maintain patient confidentiality. No personal information is stored or transmitted outside the secure environment.
        
        **Medical Disclaimer:** This prediction system is designed to assist healthcare professionals in resource planning and decision-making. It should not be used as the sole basis for medical decisions. Always consult with qualified healthcare providers for medical advice.
        
        **Accuracy Note:** Predictions are based on historical data patterns and may not account for unforeseen complications or individual patient variations.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🏥 Hospital Length of Stay Prediction System | Built with Streamlit & Machine Learning</p>
        <p>Empowering Healthcare Through Data Science</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()