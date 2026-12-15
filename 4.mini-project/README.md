# 🌾 Crop Yield Advisory Assistant

**T.I.M.E. Generative AI Mini Project – AI-15**

A data-driven Crop Yield Advisory Assistant that helps agriculture officers analyse farm data, compare crop yields, identify low-yield farms, and generate simple AI-based advisory notes.

https://cropyield123.streamlit.app/
## 🎯 Project Objective

The objective of this project is to help agriculture officers understand crop yield variations across farms and provide useful, data-based advisory notes.

The application allows users to upload farm data in CSV format, analyse yield information, identify farms with lower yields, and generate AI-powered advisory suggestions.

## 🛠️ Technologies Used

- **Python** – Main programming language
- **Streamlit** – Web application interface
- **Pandas** – Data processing and analysis
- **Groq API** – Generative AI advisory generation
- **OpenAI GPT-OSS 120B** – AI model used

## 📊 Dataset

The project uses a synthetic sample dataset named `crop_yield.csv` containing 120 farm records.

### Dataset columns

| Column | Description |
|---|---|
| farm_id | Unique farm ID |
| district | District name |
| crop | Crop cultivated |
| season | Growing season |
| rainfall_mm | Seasonal rainfall in mm |
| fertilizer_kg | Fertilizer used per acre |
| yield_qtl | Yield per acre in quintals |

The dataset is included in the `data/` folder.

## ⚙️ Application Features

1. **CSV Upload:** Upload farm data using the Streamlit file uploader.
2. **Data Validation:** Check required columns and handle empty or invalid files.
3. **Dataset Preview:** Display uploaded farm records.
4. **Farm Statistics:** Calculate total farms, districts, and crops.
5. **Yield Analysis:** Calculate average yield by district and crop.
6. **Low-Yield Identification:** Identify farms producing below 80% of the district average.
7. **District Comparison:** Visualise average crop yield across districts.
8. **AI Advisory:** Generate a simple advisory for a selected low-yield farm using the Groq API.

## 🤖 AI Workflow

1. The user uploads a CSV dataset.
2. Pandas validates and processes the uploaded data.
3. The application calculates yield averages and identifies low-yield farms.
4. The user selects a farm for analysis.
5. Relevant farm information is sent to the Groq API.
6. The AI generates a simple advisory based on the available data.
7. The advisory is displayed in the Streamlit application.

### Prompts

The
