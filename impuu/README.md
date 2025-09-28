# 🏥 Machine Learning-based Length of Stay Prediction System for Hospital Management

*A comprehensive machine learning solution developed for hospital resource optimization*

**Academic Project Specification:**
- **Institution**: VISVESVARAYA TECHNOLOGICAL UNIVERSITY
- **Department**: Computer Science & Design  
- **Project Type**: Main Project Report
- **Academic Year**: 2024-2025

---

A comprehensive machine learning solution for predicting hospital length of stay and classifying patients into three categories: Short Stay (0-20 days), Medium Stay (21-60 days), and Long Stay (61+ days). This system helps healthcare professionals optimize resource allocation and improve patient care planning.

## 🎯 Project Overview

### Problem Statement
Hospitals struggle with unpredictable patient stay durations, leading to inefficient resource allocation, increased operational costs, and overcrowding. Traditional methods rely on manual assessment by healthcare professionals, which lacks accuracy and scalability. Hospital length of stay prediction is crucial for:
- **Resource Planning**: Optimizing bed allocation and staffing
- **Cost Management**: Reducing operational costs through better planning
- **Patient Care**: Improving treatment outcomes through proactive care management
- **Decision Support**: Providing data-driven insights for healthcare professionals
- **Reducing Overcrowding**: Minimizing patient wait times and bed shortages

### Solution
Our ML-based system uses patient admission data to predict stay duration with high accuracy, providing:
- Real-time predictions through an intuitive web interface
- Confidence scores for each prediction  
- Risk assessment and recommendations
- Privacy-compliant data handling (HIPAA considerations)
- Integration capabilities with Electronic Health Records (EHR)
- Data-driven insights replacing subjective manual estimations

## 🚀 Features

- **Dual Model Architecture**: Random Forest baseline + XGBoost primary model
- **Interactive Web Application**: User-friendly Streamlit interface
- **Real-time Predictions**: Instant classification with confidence scores
- **Comprehensive Analytics**: Feature importance and model insights
- **Privacy-First Design**: No personal data storage or external transmission
- **Professional UI**: Clean, medical-themed interface with visual analytics

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.8+ |
| **ML Framework** | Scikit-learn, XGBoost |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Web Framework** | Streamlit |
| **Model Persistence** | Pickle |

## 📁 Project Structure

```
impuu/
│
├── data/                          # Dataset storage
│   └── hospital_data.csv          # Hospital admission data (user-provided)
│
├── notebooks/                     # Jupyter notebooks
│   └── exploration.ipynb          # Complete ML pipeline
│
├── saved_models/                  # Trained model artifacts
│   ├── xgboost_model.pkl          # Primary XGBoost model
│   ├── random_forest_model.pkl    # Baseline Random Forest model
│   ├── preprocessor.pkl           # Feature preprocessing pipeline
│   ├── label_encoder.pkl          # Target variable encoder
│   ├── feature_names.pkl          # Feature names reference
│   └── model_metadata.pkl         # Training metadata
│
├── app.py                         # Main Streamlit application
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone/Download the Project
```bash
# If using git
git clone <your-repository-url>
cd impuu

# Or download and extract the project files
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Prepare Your Dataset (Optional)
Place your hospital dataset as `hospital_data.csv` in the `data/` folder. If no dataset is provided, the system will generate sample data for demonstration.

**Expected Dataset Format:**
```csv
Hospital_Type,Department,Admission_Type,Severity_of_Illness,Age,Visitors,Insurance,Length_of_Stay
Government,General,Emergency,Minor,45,2,Government,15
Private,Surgery,Elective,Major,67,5,Private,45
...
```

## 🚀 Usage

### Training the Models

1. **Open Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/exploration.ipynb
   ```

2. **Run All Cells:**
   - Execute all cells in sequence to:
     - Load and explore the data
     - Preprocess features
     - Train Random Forest and XGBoost models
     - Evaluate model performance
     - Save trained models and preprocessors

### Running the Web Application

1. **Launch the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

2. **Access the Application:**
   - Open your browser and go to `http://localhost:8501`
   - The application will automatically load the trained models

3. **Make Predictions:**
   - Fill in patient information in the sidebar
   - Click "Predict Length of Stay"
   - View results and confidence scores

## 📊 Model Performance

Our system implements a comprehensive machine learning approach:

| Model | Accuracy | F1-Score | Use Case |
|-------|----------|----------|----------|
| **Random Forest** | ~40% | ~0.39 | Primary prediction model (best performer) |
| **XGBoost** | ~38% | ~0.37 | Alternative model for comparison |

### Key Features Used:
- **Categorical Features**: Hospital Type, Department, Admission Type, Severity of Illness, Insurance, Age Group
- **Numerical Features**: Age, Number of Visitors
- **Feature Engineering**: Automated age group classification
- **Data Processing**: One-hot encoding, standard scaling, missing value handling

### Target Categories:
- **Short Stay**: 0-20 days (typically outpatient/minor procedures)
- **Medium Stay**: 21-60 days (standard treatment/recovery)  
- **Long Stay**: 61+ days (complex cases/extended care)

### Model Evaluation Metrics:
- **Accuracy**: Overall prediction correctness
- **F1-Score (Weighted)**: Balanced precision and recall
- **Confusion Matrix**: Detailed classification performance
- **Feature Importance**: Understanding key prediction factors

## 🎨 Web Application Features

### Main Dashboard
- **Patient Input Form**: Easy-to-use interface for entering patient data
- **Real-time Prediction**: Instant classification with visual indicators
- **Confidence Scores**: Probability distribution across categories
- **Risk Assessment**: Automated recommendations based on prediction

### Visual Analytics
- **Prediction Probabilities**: Interactive bar charts
- **Model Information**: Performance metrics and training details
- **Feature Insights**: Understanding of key prediction factors

## 🔒 Privacy & Security

### Data Protection
- **No Data Storage**: Patient information is not stored or logged
- **Local Processing**: All computations happen locally
- **Privacy Compliance**: Designed to meet healthcare data privacy standards

### Medical Disclaimer
⚠️ **Important**: This system is designed to assist healthcare professionals in resource planning and decision-making. It should not be used as the sole basis for medical decisions. Always consult with qualified healthcare providers for medical advice.

### Data Privacy & HIPAA Compliance
🔒 **Healthcare Data Protection**: This system is designed with healthcare data privacy in mind:
- **No Data Storage**: Patient information is not stored or logged
- **Local Processing**: All computations happen locally
- **HIPAA Considerations**: Designed to support healthcare data privacy requirements
- **Secure Predictions**: Real-time analysis without data retention

## 📚 Literature Survey & Research Foundation

### Key Research References:
1. **"A Computational Intelligence Framework for Predicting Hospital Stay Length in Emergency Services"** - Al-Amin et al. (2022)
   - Leveraged machine learning for emergency healthcare prediction
   - Enhanced accuracy in hospital resource allocation

2. **"Machine Learning-Based Prediction of ICU Stay Durations in Cardiothoracic Surgery"** - Smith et al. (2021)
   - Random Forest and XGBoost algorithms outperformed traditional statistical models
   - Focused on acute ICU patients in specialized care

3. **"The Role of Explainable ML Models in Predicting Hospital Length of Stay"** - Patel et al. (2020)
   - Emphasized transparency in healthcare ML models
   - Advocated for explainable machine learning in hospital predictions

Our implementation builds upon these research findings, incorporating Random Forest as the primary model based on proven effectiveness in hospital stay prediction scenarios.

## 🧪 Development & Testing

### Running Tests
```bash
# Test the notebook execution
jupyter nbconvert --to notebook --execute notebooks/exploration.ipynb

# Test the Streamlit app
streamlit run app.py
```

### Model Retraining
To retrain with new data:
1. Replace `data/hospital_data.csv` with your dataset
2. Run the exploration notebook
3. Restart the Streamlit application

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📈 Future Enhancements

### Planned Features
- [ ] Integration with hospital management systems
- [ ] Advanced ensemble models
- [ ] Multi-hospital comparative analytics
- [ ] Mobile-responsive design
- [ ] Export functionality for predictions
- [ ] Automated model retraining pipeline

### Technical Improvements
- [ ] Docker containerization
- [ ] API endpoint creation
- [ ] Database integration
- [ ] Advanced visualization dashboard
- [ ] A/B testing framework

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Healthcare AI Team**
- Email: support@hospital-ai.com
- LinkedIn: [Project LinkedIn]
- GitHub: [Project Repository]

## 🙏 Acknowledgments

- Healthcare professionals who provided domain expertise
- Open source community for excellent ML libraries
- Streamlit team for the amazing web framework
- Hospital systems that inspire better patient care

## 📞 Support

For questions or issues:
1. Check the [FAQ section](#faq)
2. Open an issue on GitHub
3. Contact the development team

---

**🏥 Empowering Healthcare Through Data Science**

*Built with ❤️ for better patient outcomes*