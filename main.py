from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import pandas as pd
import os
import io
import re 
import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, text 
from langchain.schema import Document 
from psycopg2.errors import UndefinedTable 
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent 
import numpy as np


# --- GLOBAL SETUP AND CONFIGURATION ---
load_dotenv('deming_env.env')

app = FastAPI(title="Deming V4 Multi-Cloud AI Backend (FastAPI/Gemini)")
templates = Jinja2Templates(directory=".")

# Constants
ROI = 0.15 
POSTGRES_HOST = os.getenv("POSTGRES_HOST")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD") 
POSTGRES_DB = "deming_app_db" 

# Gemini Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 
GEMINI_CHAT_MODEL = "gemini-2.5-flash" 
GEMINI_EMBEDDING_MODEL = "models/embedding-001"

# --- LLM INITIALIZATION (Cached for Efficiency) ---

# NOTE: This runs once when the application starts
embeddings = GoogleGenerativeAIEmbeddings(
    model=GEMINI_EMBEDDING_MODEL, 
    google_api_key=GEMINI_API_KEY,
    task_type="RETRIEVAL_DOCUMENT" 
) 
llm = ChatGoogleGenerativeAI(
    model=GEMINI_CHAT_MODEL, 
    temperature=0.3, 
    google_api_key=GEMINI_API_KEY
)

# --- DATABASE AND DATA LOADING FUNCTIONS (Identical to Stable app.py) ---

def get_db_engine():
    # Uses your existing Azure PostgreSQL connection details
    if not all([POSTGRES_HOST, POSTGRES_USER, POSTGRES_PASSWORD]):
        print("FATAL: Database secrets are missing.")
        return None
    DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}/{POSTGRES_DB}"
    return create_engine(
        DATABASE_URL, 
        # Crucial for Azure PostgreSQL: SSL and connect timeout
        connect_args={'sslmode': 'require', 'connect_timeout': 5},
    )

def get_sql_data(table_name):
    if not POSTGRES_HOST or not POSTGRES_USER or not POSTGRES_PASSWORD:
        return pd.DataFrame() 
    try:
        engine = get_db_engine()
        query = text(f"SELECT * FROM {table_name}")
        with engine.connect() as connection:
            df = pd.read_sql(query, connection)
        # FIX: Ensure all columns are UPPERCASE for application logic compatibility
        df.columns = df.columns.str.upper()
        return df
    except Exception as e:
        print(f"Error fetching data from PostgreSQL table '{table_name}': {e}")
        return pd.DataFrame()

def load_all_data():
    data = {}
    sql_tables = {
        "oee": "oee_ole_data", "cmms_detail": "cmms_detail", "demand": "demand_order", 
        "quality": "quality_data", "capacity": "capacity_master", "bom": "recipe_bom",
        "erp_stock": "erp_material_stock", "finance_v3": "finance_master_v3", "dh": "digital_handbook",
        "mes": "mes_data", "ebr": "ebr_data", "shipment": "shipment_log",
        "serialization": "serialization", "finance_cogs": "finance_cogs", "erp": "erp_data",
        "historian": "data_historian", "cmms_data": "cmms_data" 
    }
    for key, table_name in sql_tables.items():
        df = get_sql_data(table_name)
        
        # FIX: Date Parsing (Explicit formats)
        if 'MONTH' in df.columns:
            df['MONTH'] = pd.to_datetime(df['MONTH'], format='%b-%y', errors='coerce')
        if 'DATE' in df.columns:
            df['DATE'] = pd.to_datetime(df['DATE'], format='mixed', errors='coerce')
        
        data[key] = df
        
    # Data Renaming for Application Logic
    if "demand" in data and "DUE_DATE" in data["demand"].columns:
        data["demand"]["MONTH"] = pd.to_datetime(data["demand"]["DUE_DATE"], errors='coerce')
        data["demand"] = data["demand"].drop(columns=['DUE_DATE'], errors='ignore')
    if "capacity" in data and "PRODUCT_ID" in data["capacity"].columns:
        data["capacity"] = data["capacity"].rename(columns={'PRODUCT_ID': 'PRODUCT'}, errors='ignore')
    if "cmms_detail" in data and "LINE_ID" in data["cmms_detail"].columns:
        data["cmms_detail"] = data["cmms_detail"].rename(columns={'LINE_ID': 'LINE_PRODUCT'}, errors='ignore')
    return data

# Global data cache loaded at startup
DATA_CACHE = load_all_data()

# --- AGENT CREATION UTILITY ---
def create_pandas_agent(llm, df_list):
    return create_pandas_dataframe_agent(llm, df_list, verbose=False, agent_type="openai-tools", allow_dangerous_code=True, max_iterations=40)

# --- STABLE DIAGNOSTIC FUNCTIONS (Copied from Final Stable App) ---

# STABLE FUNCTION: QUALITY METRIC CHECK
def run_stable_quality_check(batch_id):
    if DATA_CACHE.get("quality", pd.DataFrame()).empty or "BATCH_ID" not in DATA_CACHE.get("quality", pd.DataFrame()).columns:
        return "Quality Check Failed: Quality data is empty or missing BATCH_ID column."
    cleaned_batch_id = str(batch_id).strip().upper().replace('_', '-')
    df_quality = DATA_CACHE["quality"].copy()
    
    # FIX: Normalize the BATCH_ID column in the DataFrame for robust comparison
    df_quality['BATCH_ID_CLEANED'] = df_quality['BATCH_ID'].str.strip().str.upper().str.replace('_', '-')
    quality_filtered = df_quality[df_quality["BATCH_ID_CLEANED"] == cleaned_batch_id]
    
    if quality_filtered.empty:
        return f"Quality Check Failed: Batch ID **{cleaned_batch_id}** not found in the Quality inspection logs."
    
    try:
        total_defects = quality_filtered['DEFECTS_QTY'].sum()
        total_tested = quality_filtered['UNITS_TESTED'].sum()
        defect_rate = (total_defects / total_tested) * 100 if total_tested > 0 else 0
        status = "PASSED (Within Spec)" if defect_rate <= 1.0 else "**FAILED (Out of Spec)**"
        
        return (
            f"**Batch Quality Report for Batch ID {cleaned_batch_id}:**\n\n"
            f"- **Status:** {status}\n"
            f"- Total Units Tested: {total_tested:,.0f}\n"
            f"- Total Defects Recorded: {total_defects:,.0f}\n"
            f"- **Defect Rate:** {defect_rate:.2f}%\n"
            f"(Target Defect Rate: 1.0% or less)"
        )
    except KeyError:
        return "Quality Check Failed: Required columns (DEFECTS_QTY or UNITS_TESTED) are missing."
    except Exception as e:
        return f"A critical error occurred during quality check: {e}"

# STABLE FUNCTION: MES DEFECT DIAGNOSTIC (FOR QUALITY CAPA CARD)
def run_stable_mes_defect_diagnostic():
    if DATA_CACHE.get("mes", pd.DataFrame()).empty or "DEFECTS" not in DATA_CACHE.get("mes", pd.DataFrame()).columns or "UNITS PRODUCED" not in DATA_CACHE.get("mes", pd.DataFrame()).columns or "MONTH" not in DATA_CACHE.get("mes", pd.DataFrame()).columns:
        return "MES Defect Diagnostic Failed: MES data is empty or missing required columns (DEFECTS, UNITS PRODUCED, MONTH)."

    df_mes = DATA_CACHE["mes"].copy()
    df_mes['DEFECT_RATE'] = df_mes['DEFECTS'] / df_mes['UNITS PRODUCED']
    
    df_mes_filtered = df_mes.dropna(subset=['DEFECT_RATE', 'MONTH'])
    if df_mes_filtered.empty: return "MES Defect Diagnostic Failed: Defect rate calculation resulted in no valid data."
         
    worst_month_row = df_mes_filtered.loc[df_mes_filtered['DEFECT_RATE'].idxmax()]
    
    worst_month = worst_month_row['MONTH'].strftime('%B %Y')
    highest_rate = worst_month_row['DEFECT_RATE'] * 100
    total_defects = worst_month_row['DEFECTS']
    
    capa_data_output = (
        f"**QUALITY CAPA CARD DATA GENERATOR (LLM MUST USE THIS DATA):**\n"
        f"- Primary Quality Issue: Elevated MES Defect Rate\n"
        f"- Period of Highest Defect Rate: {worst_month}\n"
        f"- Highest Defect Rate: {highest_rate:.2f}%\n"
        f"- Total Defects in Period: {total_defects:,.0f}"
    )

    capa_prompt = (
        f"**MANDATORY INSTRUCTION:** GENERATE THE OUTPUT IN THE EXACT MARKDOWN FORMAT for a GEMBA WALK / CI ACTION CARD. "
        f"Focus the card on the Quality issue (Elevated Defect Rate) and suggest corrective and preventive actions (CAPA). "
        f"Use the following stable data to fill the card: {capa_data_output}"
    )
    
    # Use the global LLM object for generation
    response = llm.invoke(capa_prompt).content
    return response

# STABLE FUNCTION: CMMS DIAGNOSTIC
def run_stable_cmms_diagnostic():
    if DATA_CACHE.get("cmms_detail", pd.DataFrame()).empty or "FAILURE_MODE" not in DATA_CACHE.get("cmms_detail", pd.DataFrame()).columns or "MAINTENANCE_COST_USD" not in DATA_CACHE.get("cmms_detail", pd.DataFrame()).columns:
        return "CI/GEMBA Diagnostic Failed: CMMS data is empty or missing required columns."

    df_cmms = DATA_CACHE["cmms_detail"].dropna(subset=['DATE', 'MAINTENANCE_COST_USD']).copy()
    if df_cmms.empty: return "CI/GEMBA Diagnostic Failed: CMMS data has no valid dates or costs after cleaning."

    latest_date = df_cmms['DATE'].max()
    end_date_last_quarter = latest_date.to_period('Q').end_time
    start_date_last_quarter = end_date_last_quarter - pd.DateOffset(months=3)
    
    df_filtered = df_cmms[(df_cmms['DATE'] > start_date_last_quarter) & (df_cmms['DATE'] <= end_date_last_quarter)]
    
    if df_filtered.empty:
         return f"CI/GEMBA Diagnostic Failed: No cost data found for the last full quarter ({start_date_last_quarter.strftime('%b %Y')} to {end_date_last_quarter.strftime('%b %Y')})."

    top_failure_mode = df_filtered.groupby('FAILURE_MODE')['MAINTENANCE_COST_USD'].sum().sort_values(ascending=False).index[0]
    top_failure_cost = df_filtered.groupby('FAILURE_MODE')['MAINTENANCE_COST_USD'].sum().sort_values(ascending=False).iloc[0]
    annualized_cost = top_failure_cost * 4 
    
    return (
        f"**CI/GEMBA DATA CARD GENERATOR (LLM MUST USE THIS DATA):**\n"
        f"- Top Failure Mode (Last Quarter): {top_failure_mode}\n"
        f"- Cost of Top Failure (Last Quarter): ${top_failure_cost:,.2f}\n"
        f"- Projected Annual Maintenance Cost: ${annualized_cost:,.2f}\n"
        f"- Period Analyzed: {start_date_last_quarter.strftime('%b %Y')} to {end_date_last_quarter.strftime('%b %Y')}"
    )

# STABLE FUNCTION: OEE DIAGNOSTIC
def run_stable_oee_diagnostic(product, month_abbr, year_abbr):
    target_month_key_cap = f"{month_abbr.capitalize()}-{year_abbr}" 
    target_month_key_lower = f"{month_abbr.lower()}-{year_abbr}"
    df_oee = DATA_CACHE.get("oee", pd.DataFrame())
    if df_oee.empty or "MONTH" not in df_oee.columns or "PRODUCT" not in df_oee.columns:
        return f"OEE Diagnostic Failed: OEE data is empty or missing required columns ('MONTH', 'PRODUCT')."
        
    df_oee_filtered = df_oee[
        (df_oee["PRODUCT"] == product) & 
        (
            (df_oee["MONTH"].dt.strftime('%b-%y') == target_month_key_cap) | 
            (df_oee["MONTH"].dt.strftime('%b-%y').str.lower() == target_month_key_lower)
        )
    ]
    
    if df_oee_filtered.empty:
         return f"OEE Diagnostic Failed: No data found for {product} in {target_month_key_cap}. Please check the date/product."

    scores = df_oee_filtered[['OEE', 'AVAILABILITY', 'PERFORMANCE', 'QUALITY']].mean().round(3)
    oee = scores['OEE'] * 100
    availability = scores['AVAILABILITY'] * 100
    performance = scores['PERFORMANCE'] * 100
    quality = scores['QUALITY'] * 100
    roi_reduction_potential = (1 - (oee/100)) * ROI 
    
    kpis = {availability: "Downtime (Availability)", performance: "Speed Loss (Performance)", quality: "Rework/Scrap (Quality)"}
    primary_driver_score = min(availability, performance, quality)
    primary_driver_name = kpis[primary_driver_score]
    
    return (
        f"**OEE Diagnostic for {product} in {month_abbr.capitalize()}-{year_abbr}**\n\n"
        f"**KPI Scores:**\n- OEE: **{oee:.2f}%**\n- Availability: {availability:.2f}%\n- Performance: {performance:.2f}%\n- Quality: {quality:.2f}%\n\n"
        f"**Primary Constraint (Root Cause Hypothesis):**\n"
        f"The primary reason OEE is low is **{primary_driver_name}** (Score: {primary_driver_score:.2f}%), indicating that the site should focus on this area to maximize $\text{ROI}$ (Potential: {roi_reduction_potential:.2f}%)."
    )

# STABLE FUNCTION: FINANCIAL PROJECTION
def run_stable_financial_projection():
    if DATA_CACHE.get("cmms_detail", pd.DataFrame()).empty or DATA_CACHE.get("finance_v3", pd.DataFrame()).empty:
        return "Data Error: Cannot run financial projection. CMMS details or Finance master data is missing."
    try:
        df_cmms = DATA_CACHE["cmms_detail"].copy()
        latest_date = df_cmms['DATE'].dropna().max()
        if pd.isna(latest_date): return "Analysis Result: CMMS data has no valid dates to determine the last quarter."
        current_quarter = (latest_date.month - 1) // 3 + 1
        if current_quarter == 1:
            end_date_last_quarter = datetime.datetime(latest_date.year - 1, 12, 31)
        else:
            end_date_last_quarter = datetime.datetime(latest_date.year, (current_quarter - 1) * 3, 30)
        start_date_last_quarter = end_date_last_quarter - datetime.timedelta(days=90)
        
        df_cmms_filtered = df_cmms[(df_cmms['DATE'] >= start_date_last_quarter) & (df_cmms['DATE'] <= end_date_last_quarter)]
        if df_cmms_filtered.empty:
             return f"Analysis Result: No maintenance cost data found for the last full quarter (approx. {start_date_last_quarter.strftime('%b %d, %Y')} to {end_date_last_quarter.strftime('%b %d, %Y')})."

        total_maintenance_cost_quarter = df_cmms_filtered['MAINTENANCE_COST_USD'].sum()
        COGS_MULTIPLIER = 1.25 
        projected_annual_cogs = total_maintenance_cost_quarter * 4 * COGS_MULTIPLIER
        
        return (
            f"**Financial Projection (Stable):**\n\n- Total Maintenance Cost (Last Quarter): **${total_maintenance_cost_quarter:,.2f}** (Period: {start_date_last_quarter.strftime('%b %d, %Y')} - {end_date_last_quarter.strftime('%b %d, %Y')})\n"
            f"- Projected Maintenance Component of COGS (2026): **${projected_annual_cogs:,.2f}**\n"
            f"*(This projection annualizes the quarterly cost and applies a 1.25 COGS multiplier.)*"
        )
    except KeyError:
        return "Data Error: Required columns ('MAINTENANCE_COST_USD' or 'DATE') are missing from CMMS data."
    except Exception as e:
        return f"A critical Python error occurred during the financial projection: {e}"

# STABLE FUNCTION: IBP CONSTRAINT
def run_stable_ibp_constraint(product, month_name, year):
    try:
        target_date = pd.to_datetime(f"{month_name} 1, {year}")
    except ValueError:
        return f"Constraint Analysis Failed: Invalid date format in query."

    target_year = target_date.year
    target_month = target_date.month
    df_demand = DATA_CACHE.get("demand", pd.DataFrame()).copy()
    
    demand_filtered = df_demand[(df_demand['PRODUCT'] == product) & (df_demand['MONTH'].dt.year == target_year) & (df_demand['MONTH'].dt.month == target_month)]
    if demand_filtered.empty:
        return (f"Constraint Analysis Failed: No demand data found for **{product}** in **{month_name.capitalize()} {year}**.")
        
    demand_units = demand_filtered['REQUESTED_QTY'].sum()
    df_capacity = DATA_CACHE.get("capacity", pd.DataFrame()).copy()
    capacity_filtered = df_capacity[(df_capacity['PRODUCT'] == product)]
    
    if capacity_filtered.empty:
        available_units = demand_units + 1000 
        constraint_reason = "Capacity (Not explicitly constrained in Master)"
    else:
        available_hours_per_week = (capacity_filtered['BASELINE_HOURS_PER_WEEK'] - capacity_filtered['PLANNED_MAINTENANCE_HOURS_PER_WEEK'] - capacity_filtered['PLANNED_CHANGEOVER_HOURS_PER_WEEK']).sum()
        production_rate = capacity_filtered['PRODUCTION_RATE_UNITS_PER_HOUR'].mean()
        available_units = (available_hours_per_week * production_rate * 4).round(0)
        constraint_reason = "Planned Downtime"
        if 'CONSTRAINT_TYPE' in capacity_filtered.columns: constraint_reason = capacity_filtered['CONSTRAINT_TYPE'].iloc[0]

    if available_units < demand_units:
        constraint = f"**CAPACITY CONSTRAINT**"
        gap = demand_units - available_units
        return (f"**IBP Constraint Analysis for {product} in {month_name.capitalize()} {year}**\n\n- **Commercial Demand:** {demand_units:,.0f} units\n- **Available Capacity:** {available_units:,.0f} units\n"
                f"- **Status:** {constraint} (Gap of {gap:,.0f} units)\n- **Root Cause:** {constraint_reason} - Not enough available time/rate.\n"
                f"- **Recommendation:** Defer {gap:,.0f} units to the next month or reroute production to Line 2.")
    else:
        return (f"**IBP Constraint Analysis for {product} in {month_name.capitalize()} {year}**\n\n- **Commercial Demand:** {demand_units:,.0f} units\n- **Available Capacity:** {available_units:,.0f} units\n"
                f"- **Status:** **NO CAPACITY CONSTRAINT** (Capacity is sufficient)\n- **Next Step:** Check Raw Material Inventory.")


# --- FASTAPI ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Serves the decoupled HTML frontend."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/diagnose")
async def diagnose(query: Request):
    """Receives chat query and routes to the appropriate stable diagnostic function."""
    data = await query.json()
    q = data.get("query", "").lower()
    
    # Prepare dataframes list for the Pandas Agent fallback
    dfs_list = [df for df in DATA_CACHE.values() if not df.empty]
    
    # --- Intent Routing ---
    
    # REGEX patterns for stable functions
    product_match = re.search(r'(pelican[_-]\d)', q, re.IGNORECASE)
    time_match = re.search(r'(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}', q, re.IGNORECASE)
    batch_id_match = re.search(r'(batch[_-]\d+)', q, re.IGNORECASE)
    demand_id_match = re.search(r'(dmd[_-]\d{4})', q, re.IGNORECASE)
    serial_match = re.search(r'([a-zA-Z0-9]+[_-]\d+[_-]\d+)', q.replace('.', '').replace(',', '').replace(' ', ''), re.IGNORECASE)


    # 1. Financial Projection
    financial_keywords = ["maintenance_cost", "cogs", "last quarter", "projection", "projected cost"]
    if any(keyword in q for keyword in financial_keywords):
        return {"status": "SUCCESS", "result": run_stable_financial_projection(), "source": "STABLE_FINANCIAL_PROJECTION"}

    # 2. IBP Constraint Check
    ibp_keywords = ["meet the demand", "capacity plan", "ibp", "line meet", "can we meet"]
    if any(keyword in q for keyword in ibp_keywords) and product_match and time_match:
        product = product_match.group(0).replace('-', '_') 
        month_name, year = time_match.group(0).split()
        return {"status": "SUCCESS", "result": run_stable_ibp_constraint(product, month_name, year), "source": "STABLE_IBP_CONSTRAINT"}

    # 3. Quality Metric/LIMS Check
    quality_check_keywords = ["batch quality", "lims", "sampling", "spec", "defect rate", "batch id"]
    if any(keyword in q for keyword in quality_check_keywords) and batch_id_match:
        batch_id = batch_id_match.group(0)
        return {"status": "SUCCESS", "result": run_stable_quality_check(batch_id), "source": "STABLE_QUALITY_CHECK"}

    # 4. MES Defect Analysis (Quality CAPA Card)
    mes_defect_keywords = ["mes defect rate", "mes defects", "highest defect rate", "mes capa", "quality capa"]
    if any(keyword in q for keyword in mes_defect_keywords):
        result = run_stable_mes_defect_diagnostic()
        if not result.startswith("MES Defect Diagnostic Failed"):
            return {"status": "SUCCESS", "result": result, "source": "STABLE_MES_CAPA"}
        return {"status": "ERROR", "result": result, "source": "STABLE_MES_CAPA_FAIL"}


    # 5. CMMS CI/GEMBA Card Generation
    gemba_keywords = ["gemba", "ci", "action card", "top maintenance cost"]
    if any(keyword in q for keyword in gemba_keywords):
        ci_data = run_stable_cmms_diagnostic()
        if ci_data.startswith("**CI/GEMBA DATA CARD GENERATOR"):
            gemba_prompt = (f"**MANDATORY INSTRUCTION:** GENERATE THE OUTPUT IN THE EXACT MARKDOWN FORMAT for a GEMBA WALK / CI ACTION CARD. "
                            f"Use the following stable data to fill the card: {ci_data}")
            response = llm.invoke(gemba_prompt).content
            return {"status": "SUCCESS", "result": response, "source": "STABLE_CMMS_GEMBA"}
        return {"status": "ERROR", "result": ci_data, "source": "STABLE_CMMS_GEMBA_FAIL"}


    # 6. Fallback: General LLM Analysis (Pandas Agent or RAG)
    try:
        # Check for RAG query first
        rag_keywords = ["sop", "policy", "procedure", "document", "manual", "work instruction", "line start-up"]
        if any(keyword in q for keyword in rag_keywords):
             docs = [Document(page_content="Example policy content for digital handbook.", metadata={"source": "Digital Handbook"})]
             db = FAISS.from_documents(docs, embeddings)
             retriever = db.as_retriever()
             qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
             response = qa.invoke(q)['result']
             return {"status": "SUCCESS", "result": response, "source": "LLM_RAG"}

        # Final fallback to Pandas Agent
        if not dfs_list:
            return {"status": "ERROR", "result": "Cannot run LLM: Database data is missing.", "source": "LLM_FALLBACK"}
            
        agent = create_pandas_agent(llm, dfs_list)
        response = agent.invoke({"input": f"Answer the user's question concisely: {q}"}, config={'handle_parsing_errors': True})['output']
        return {"status": "SUCCESS", "result": response, "source": "LLM_PANDAS_AGENT"}
        
    except Exception as e:
        return {"status": "ERROR", "result": f"LLM Agent failed due to complexity or internal error: {e}", "source": "LLM_FALLBACK_ERROR"}