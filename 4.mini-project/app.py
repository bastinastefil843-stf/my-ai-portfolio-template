
import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd
from groq import Groq
from dotenv import load_dotenv


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Crop Yield Advisory Assistant",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Crop Yield Advisory Assistant")
st.write(
    "Analyze farm data and generate AI-based "
    "agricultural advisories."
)


# --------------------------------
# 2. LOAD ENVIRONMENT VARIABLES
# --------------------------------

load_dotenv(override=True)


def get_api_key():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = None

    return api_key.strip() if api_key else None


# --------------------------------
# 3. REQUIRED CSV COLUMNS
# --------------------------------

REQUIRED_COLUMNS = [
    "farm_id",
    "district",
    "crop",
    "season",
    "rainfall_mm",
    "fertilizer_kg",
    "yield_qtl"
]


# --------------------------------
# 4. CSV FILE UPLOAD
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload crop_yield.csv",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        df.columns = df.columns.str.strip()

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )
            st.stop()

        # Convert numeric columns
        numeric_columns = [
            "rainfall_mm",
            "fertilizer_kg",
            "yield_qtl"
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        # --------------------------------
        # 5. DATASET PREVIEW
        # --------------------------------

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # --------------------------------
        # 6. DATASET OVERVIEW
        # --------------------------------

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Farms", len(df))

        with col2:
            st.metric(
                "Total Districts",
                df["district"].nunique()
            )

        with col3:
            st.metric(
                "Total Crops",
                df["crop"].nunique()
            )

        # --------------------------------
        # 7. DATA ANALYSIS
        # --------------------------------

        analysis_df = df.dropna(
            subset=[
                "farm_id",
                "district",
                "crop",
                "yield_qtl"
            ]
        ).copy()

        if analysis_df.empty:
            st.warning(
                "No valid farm records available for analysis."
            )
            st.stop()

        # Average yield by district
        st.subheader("Average Yield by District")

        district_avg = (
            analysis_df.groupby("district")["yield_qtl"]
            .mean()
            .reset_index(name="district_avg_yield")
        )

        st.bar_chart(
            district_avg,
            x="district",
            y="district_avg_yield"
        )

        # Average yield by crop and district
        st.subheader(
            "Average Yield by Crop and District"
        )

        crop_district_avg = (
            analysis_df.groupby(
                ["district", "crop"]
            )["yield_qtl"]
            .mean()
            .reset_index(name="average_yield")
        )

        st.dataframe(
            crop_district_avg,
            use_container_width=True
        )

        # --------------------------------
        # 8. LOW-YIELD FARM IDENTIFICATION
        # --------------------------------

        farm_comparison = analysis_df.merge(
            crop_district_avg,
            on=["district", "crop"],
            how="left"
        )

        farm_comparison["yield_threshold"] = (
            farm_comparison["average_yield"] * 0.80
        )

        low_yield_farms = farm_comparison[
            farm_comparison["yield_qtl"]
            < farm_comparison["yield_threshold"]
        ].copy()

        st.subheader("Low-Yield Farms")

        st.write(
            "Farms producing below 80% of the average "
            "for the same crop in their district."
        )

        st.metric(
            "Low-Yield Farms Identified",
            len(low_yield_farms)
        )

        st.dataframe(
            low_yield_farms,
            use_container_width=True
        )

        # --------------------------------
        # 9. AI ADVISORY USING GROQ
        # --------------------------------

        st.divider()

        st.header("🤖 AI Agricultural Advisory")

        if low_yield_farms.empty:

            st.info("No low-yield farms identified.")

        else:

            farm_options = (
                low_yield_farms["farm_id"]
                .astype(str)
                .tolist()
            )

            selected_farm = st.selectbox(
                "Select a low-yield farm",
                farm_options
            )

            selected_row = low_yield_farms[
                low_yield_farms["farm_id"].astype(str)
                == selected_farm
            ].iloc[0]

            farm_data = {
                "farm_id": str(selected_row["farm_id"]),
                "district": str(selected_row["district"]),
                "crop": str(selected_row["crop"]),
                "season": str(selected_row["season"]),
                "rainfall_mm": (
                    None
                    if pd.isna(selected_row["rainfall_mm"])
                    else float(selected_row["rainfall_mm"])
                ),
                "fertilizer_kg": (
                    None
                    if pd.isna(selected_row["fertilizer_kg"])
                    else float(selected_row["fertilizer_kg"])
                ),
                "yield_qtl": float(
                    selected_row["yield_qtl"]
                ),
                "average_yield": float(
                    selected_row["average_yield"]
                ),
                "yield_threshold": float(
                    selected_row["yield_threshold"]
                )
            }

            st.write("### Selected Farm Information")
            st.json(farm_data)

            if st.button("Generate AI Advisory"):

                api_key = get_api_key()

                if not api_key:

                    st.error(
                        "Groq API key not found. "
                        "Check your .env file."
                    )

                else:

                    prompt_path = (
                        Path(__file__).parent
                        / "prompts"
                        / "advisory_prompt.txt"
                    )

                    try:

                        prompt = prompt_path.read_text(
                            encoding="utf-8"
                        )

                        client = Groq(api_key=api_key)

                        with st.spinner(
                            "Generating AI advisory..."
                        ):

                            response = (
                                client.chat.completions.create(
                                    model="openai/gpt-oss-120b",

                                    messages=[
                                        {
                                            "role": "system",
                                            "content": prompt
                                        },
                                        {
                                            "role": "user",
                                            "content": json.dumps(
                                                farm_data
                                            )
                                        }
                                    ],

                                    temperature=0.2,
                                    max_completion_tokens=500,
                                    reasoning_effort="low"
                                )
                            )

                        advisory = (
                            response.choices[0]
                            .message.content
                        )

                        if advisory and advisory.strip():

                            st.session_state["advisory"] = (
                                advisory.strip()
                            )

                            st.session_state[
                                "advisory_farm"
                            ] = selected_farm

                        else:

                            st.error(
                                "The AI returned an empty advisory."
                            )

                    except FileNotFoundError:

                        st.error(
                            "Prompt file not found. "
                            "Check prompts/advisory_prompt.txt."
                        )

                    except Exception as e:

                        st.error(
                            f"Could not generate advisory: {e}"
                        )

            # Display generated advisory
            if (
                st.session_state.get("advisory")
                and st.session_state.get("advisory_farm")
                == selected_farm
            ):

                st.subheader("Generated English Advisory")

                st.success(
                    st.session_state["advisory"]
                )

    except Exception as e:

        st.error(
            f"Could not read the CSV file: {e}"
        )

else:

    st.info(
        "Please upload your crop_yield.csv file to begin."
    )
