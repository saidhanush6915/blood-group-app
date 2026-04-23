import streamlit as st 
import os 

from PIL import Image 

import database 
import preprocessing 

from model import BloodGroupPredictor 

from fpdf import FPDF 
import tempfile 
import datetime 
 

# --- PAGE CONFIGURATION & CUSTOM CSS --- 

st.set_page_config(page_title="AI Blood Group Predictor", layout="wide", page_icon=" ") 
 

st.markdown(""" 

<style> 

    /* Main container background */ 

    .stApp { 

        background-color: #0d1117; 

        color: #c9d1d9; 

    } 
     

    /* Headers */ 

    h1, h2, h3 { 

        color: #ff4b4b; 

        font-family: 'Inter', sans-serif; 

    } 
     

    /* Buttons */ 

    .stButton>button { 

        background: linear-gradient(90deg, #ff4b4b 0%, #ff7373 100%); 

        color: white; 

        border: none; 

        border-radius: 8px; 

        padding: 0.5rem 1rem; 

        transition: all 0.3s ease; 

    } 

    .stButton>button:hover { 

        transform: translateY(-2px); 

        box-shadow: 0 4px 12px rgba(255, 75, 75, 0.4); 

    } 
     

    /* Sidebar */ 

    [data-testid="stSidebar"] { 

        background-color: #161b22; 

        border-right: 1px solid #30363d; 

    } 
     

    /* Metrics / Cards */ 

    div[data-testid="metric-container"] { 

        background-color: #21262d; 

        border: 1px solid #30363d; 

        padding: 1rem; 

        border-radius: 8px; 

        box-shadow: 0 4px 6px rgba(0,0,0,0.1); 

    } 

</style> 

""", unsafe_allow_html=True) 
 

# Initialize Database 

database.init_db() 
 

# --- UTILITY FUNCTIONS --- 

@st.cache_resource
def get_predictor(mode, version=3): # Added version to invalidate old cache
    return BloodGroupPredictor(mode=mode)

def generate_pdf_report(patient_info, prediction_result, confidence, mode): 

    pdf = FPDF() 
    pdf.add_page() 

    pdf.set_font("Arial", size=15, style='B') 

    pdf.cell(200, 10, txt="Blood Group Prediction Report", ln=1, align='C') 

    pdf.line(10, 20, 200, 20) 
     

    pdf.set_font("Arial", size=12) 

    pdf.ln(10) 

    pdf.cell(200, 10, txt=f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=1) 

    pdf.ln(5) 
     

    pdf.set_font("Arial", size=12, style='B') 

    pdf.cell(200, 10, txt="Patient Information:", ln=1) 

    pdf.set_font("Arial", size=12) 

    pdf.cell(200, 10, txt=f"ID: {patient_info['id']}", ln=1) 

    pdf.cell(200, 10, txt=f"Name: {patient_info['name']}", ln=1) 

    pdf.cell(200, 10, txt=f"Age: {patient_info['age']}", ln=1) 

    pdf.cell(200, 10, txt=f"Gender: {patient_info['gender']}", ln=1) 

    pdf.ln(10) 
     

    pdf.set_font("Arial", size=12, style='B') 

    pdf.cell(200, 10, txt="Prediction Details:", ln=1) 

    pdf.set_font("Arial", size=12) 

    pdf.cell(200, 10, txt=f"Analysis Mode: {mode}", ln=1) 

    pdf.cell(200, 10, txt=f"Predicted Blood Group: {prediction_result}", ln=1) 

    pdf.cell(200, 10, txt=f"Confidence Score: {confidence*100:.2f}%", ln=1) 
     

    # Save to a temporary file 

    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") 

    pdf.output(temp_pdf.name) 

    return temp_pdf.name 
 

# --- SIDEBAR NAVIGATION --- 

st.sidebar.title("  AI Blood Group Predictor") 

st.sidebar.markdown("---") 

page = st.sidebar.radio("Navigation", ["Dashboard", "Patient Registration", "AI Prediction", "History"]) 
 

st.sidebar.markdown("---") 

st.sidebar.info("Powered by MobileNetV2 and OpenCV") 
 

# --- PAGE: DASHBOARD --- 

if page == "Dashboard": 

    st.title("Welcome to the AI Blood Group Prediction System") 

    st.markdown(""" 

    This advanced medical diagnostics system leverages deep learning (MobileNetV2) and image 

processing to predict blood groups with high accuracy. 
     

    **Features:** 

    -       **Blood Slide Analysis**: Detects agglutination patterns. 

    -       **Fingerprint Analysis**: Non-invasive blood group prediction. 

    -       **Automated Reporting**: Instant digital records. 
    """) 
     

    col1, col2, col3 = st.columns(3) 

    patients = database.get_all_patients() 

    col1.metric("Registered Patients", len(patients)) 

    col2.metric("Supported Blood Groups", "8") 

    col3.metric("AI Model", "MobileNetV2") 
 

# --- PAGE: PATIENT REGISTRATION --- 

elif page == "Patient Registration": 

    st.title("Register New Patient") 
     

    with st.form("patient_form"): 

        col1, col2 = st.columns(2) 

        with col1: 

            p_id = st.text_input("Patient ID (Unique)") 

            p_name = st.text_input("Full Name") 

        with col2: 

            p_age = st.number_input("Age", min_value=0, max_value=120, step=1) 

            p_gender = st.selectbox("Gender", ["Male", "Female", "Other"]) 
             

        submit = st.form_submit_button("Register Patient") 
         

        if submit: 

            if p_id and p_name: 

                success = database.add_patient(p_id, p_name, p_age, p_gender) 

                if success: 

                    st.success(f"Patient {p_name} registered successfully!") 

                else: 

                    st.error("Error: Patient ID already exists.") 

            else: 

                st.warning("Please fill in ID and Name.") 
 

# --- PAGE: AI PREDICTION --- 

elif page == "AI Prediction": 

    st.title("AI Analysis & Prediction") 
     

    patients = database.get_all_patients() 

    patient_dict = {f"{p[1]} - {p[2]}": {"id": p[1], "name": p[2], "age": p[3], "gender": p[4]} for p in 

patients} 
     

    if not patient_dict: 

        st.warning("Please register a patient first.") 

    else: 

        selected_patient = st.selectbox("Select Patient", list(patient_dict.keys())) 

        patient_info = patient_dict[selected_patient] 
         

        mode = st.radio("Select Analysis Mode", ["Blood Image (Agglutination)", "Fingerprint Image"]) 
         

        uploaded_file = st.file_uploader("Upload Image (JPG, PNG)", type=['jpg', 'jpeg', 'png']) 
         

        if uploaded_file is not None: 

            # Save uploaded file temporarily 

            os.makedirs("temp_uploads", exist_ok=True) 

            file_path = os.path.join("temp_uploads", uploaded_file.name) 

            with open(file_path, "wb") as f: 

                f.write(uploaded_file.getbuffer()) 
                 

            col1, col2 = st.columns(2) 
             

            with col1: 

                st.subheader("Original Image") 

                image = Image.open(uploaded_file) 

                st.image(image, use_column_width=True) 
                 

            with col2: 

                if st.button("Run AI Analysis", use_container_width=True): 

                    with st.spinner("Processing image and running model..."): 

                        try: 

                            # 1. Preprocessing 

                            img_batch, img_resized = preprocessing.preprocess_image(file_path) 
                             

                            st.subheader("Processed Image") 
                             

                            if "Blood Image" in mode: 

                                # Show agglutination highlights 

                                highlighted = preprocessing.highlight_agglutination(file_path) 

                                st.image(highlighted, caption="Agglutination Detection", use_column_width=True) 

                                predictor = get_predictor("blood_image") 

                            else: 

                                st.image(img_resized, caption="Enhanced Fingerprint", use_column_width=True) 

                                predictor = get_predictor("fingerprint") 
                                 

                            # 2. Prediction 

                            bg, conf = predictor.predict(img_batch, file_path=file_path) 
                             

                            # Display Result clearly 

                            st.markdown("---") 

                            st.markdown(f"###        Predicted Blood Group: **{bg}**") 
                            st.progress(conf) 

                            st.caption(f"Confidence Score: {conf*100:.2f}%") 
                             

                            # 3. Save to DB 

                            database.add_prediction(patient_info['id'], file_path, mode, bg, conf) 

                            st.success("Result saved to database.") 
                             

                            # 4. Report Generation 

                            pdf_path = generate_pdf_report(patient_info, bg, conf, mode) 

                            with open(pdf_path, "rb") as pdf_file: 

                                st.download_button( 

                                    label="     Download PDF Report", 

                                    data=pdf_file, 

                                    file_name=f"{patient_info['id']}_report.pdf", 

                                    mime="application/pdf", 

                                    use_container_width=True 
                                ) 
                                 

                        except Exception as e: 

                            st.error(f"An error occurred during analysis: {str(e)}") 
 

# --- PAGE: HISTORY --- 

elif page == "History": 

    st.title("Patient History") 
     

    patients = database.get_all_patients() 

    patient_dict = {f"{p[1]} - {p[2]}": p[1] for p in patients} 
     

    if not patient_dict: 

        st.info("No patients registered yet.") 

    else: 

        selected_patient = st.selectbox("Select Patient to view history", list(patient_dict.keys())) 

        p_id = patient_dict[selected_patient] 
         

        history = database.get_patient_history(p_id) 
         

        if not history: 

            st.warning("No predictions found for this patient.") 

        else: 

            for record in history: 

                with st.expander(f"Prediction on {record[6]} - Result: {record[4]}"): 

                    st.write(f"**Mode:** {record[3]}") 

                    st.write(f"**Confidence:** {record[5]*100:.2f}%") 

                    try: 

                        st.image(record[2], width=200) 

                    except:
                        jls_extract_var = st
                        jls_extract_var.error("Original image not found.")