import os
import time
import requests
import pandas as pd
from io import StringIO
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows
import numpy as np
from dotenv import load_dotenv
import re
from unstract.llmwhisperer import LLMWhispererClientV2
from unstract.llmwhisperer.client_v2 import LLMWhispererClientException
from sop_engine import SOPEngine

# Load environment variables from .env file
load_dotenv()

# =====================
# CONFIG
# =====================
# Load API keys from .env file
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Load all three LLMWhisperer API keys
LLMWHISPERER_API_KEYS = [
    os.getenv("LLMWHISPERER_API_KEY_1"),
    os.getenv("LLMWHISPERER_API_KEY_2"), 
    os.getenv("LLMWHISPERER_API_KEY_3")
]

# Filter out None/empty keys and validate
LLMWHISPERER_API_KEYS = [key for key in LLMWHISPERER_API_KEYS if key and key.strip()]

# Validate required environment variables
if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")
if not LLMWHISPERER_API_KEYS:
    raise ValueError("No valid LLMWHISPERER_API_KEY found in .env file. Please set at least LLMWHISPERER_API_KEY_1")

print(f"🔑 Loaded {len(LLMWHISPERER_API_KEYS)} LLMWhisperer API key(s)")

MODEL = "x-ai/grok-code-fast-1"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json"
}

# =====================
# LLMWhisperer API Key Manager
# =====================
class LLMWhispererKeyManager:
    """Manages rotation of LLMWhisperer API keys when daily limits are hit"""
    
    def __init__(self, api_keys):
        self.api_keys = api_keys
        self.current_key_index = 0
        self.failed_keys = set()  # Track which keys have failed today
        self.successful_keys = set()  # Track which keys have worked
        self.total_attempts = 0
        
    def get_current_key(self):
        """Get the current API key to use"""
        if self.current_key_index < len(self.api_keys):
            return self.api_keys[self.current_key_index]
        return None
    
    def mark_key_failed(self, reason="Daily limit exceeded"):
        """Mark current key as failed and rotate to next"""
        current_key = self.get_current_key()
        if current_key:
            self.failed_keys.add(current_key)
            print(f"❌ API key {self.current_key_index + 1} failed: {reason}")
        
        self.current_key_index += 1
        if self.current_key_index < len(self.api_keys):
            print(f"🔄 Rotating to API key {self.current_key_index + 1}")
            print(f"📊 Key Status: {self.get_key_status()}")
            return True
        else:
            print(f"❌ All {len(self.api_keys)} API keys have been exhausted")
            print(f"📊 Final Status: {self.get_key_status()}")
            return False
    
    def mark_key_successful(self):
        """Mark current key as successful"""
        current_key = self.get_current_key()
        if current_key:
            self.successful_keys.add(current_key)
            print(f"✅ API key {self.current_key_index + 1} is working successfully")
    
    def has_available_keys(self):
        """Check if there are still available keys to try"""
        return self.current_key_index < len(self.api_keys)
    
    def get_key_status(self):
        """Get detailed status of all keys for logging"""
        status = []
        for i, key in enumerate(self.api_keys):
            if i < self.current_key_index:
                status.append(f"Key {i+1}: ❌ Failed")
            elif i == self.current_key_index:
                status.append(f"Key {i+1}: 🔄 Current")
            else:
                status.append(f"Key {i+1}: ⏳ Available")
        return " | ".join(status)
    
    def get_summary(self):
        """Get a summary of key usage"""
        return {
            'total_keys': len(self.api_keys),
            'current_key': self.current_key_index + 1 if self.current_key_index < len(self.api_keys) else None,
            'failed_keys': len(self.failed_keys),
            'successful_keys': len(self.successful_keys),
            'remaining_keys': max(0, len(self.api_keys) - self.current_key_index),
            'total_attempts': self.total_attempts
        }

# Initialize the key manager
key_manager = LLMWhispererKeyManager(LLMWHISPERER_API_KEYS)

# =====================
# Helper: Call OpenRouter API
# =====================
def call_openrouter(messages):
    print(f"🤖 Calling OpenRouter API with model: {MODEL}")
    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    
    try:
        r = requests.post(OPENROUTER_URL, headers=HEADERS, json=payload, timeout=120)
        r.raise_for_status()
        response = r.json()
        content = response["choices"][0]["message"]["content"]
        print(f"✅ API call successful. Response length: {len(content)} characters")
        return content
    except requests.exceptions.RequestException as e:
        print(f"❌ API request error: {e}")
        return ""
    except KeyError as e:
        print(f"❌ Unexpected API response format: {e}")
        return ""
    except Exception as e:
        print(f"❌ Unexpected error in API call: {e}")
        return ""

# =====================
# Step 1: Extract PDF with LLMWhisperer
# =====================
def get_text_cache_filename(pdf_path):
    """Generate cache filename based on PDF name"""
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join("Extracted_Text", f"{base_name}_extracted_text.txt")

def load_cached_text(pdf_path):
    """Load previously extracted text from cache file"""
    cache_file = get_text_cache_filename(pdf_path)
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_text = f.read().strip()
            
            if cached_text:
                print(f"📋 Found cached text file: {cache_file}")
                print(f"✅ Loaded cached text! Length: {len(cached_text)} characters")
                return cached_text
            else:
                print(f"⚠️ Cached text file is empty: {cache_file}")
                return ""
        except Exception as e:
            print(f"❌ Error reading cached text: {e}")
            return ""
    else:
        print(f"📭 No cached text file found: {cache_file}")
        return ""

def save_extracted_text(pdf_path, text):
    """Save extracted text to cache file for future use"""
    if not text:
        return
    
    cache_file = get_text_cache_filename(pdf_path)
    try:
        # Ensure the Extracted_Text directory exists
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        
        with open(cache_file, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"💾 Saved extracted text to: {cache_file}")
    except Exception as e:
        print(f"❌ Error saving text cache: {e}")

def create_sample_text_file(pdf_path):
    """Create a sample text file for testing (if you want to manually add extracted text)"""
    cache_file = get_text_cache_filename(pdf_path)
    
    if not os.path.exists(cache_file):
        sample_text = """# Sample Annual Report Text
# 
# Instructions: Replace this content with the actual extracted text from your PDF
# The AI will process this text to extract financial statements
#
# You can:
# 1. Copy-paste text from your PDF here
# 2. Use any PDF to text converter output
# 3. Let LLMWhisperer extract it automatically (when quota available)

SAMPLE CONTENT - REPLACE WITH ACTUAL ANNUAL REPORT TEXT
"""
        try:
            # Ensure the Extracted_Text directory exists
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write(sample_text)
            print(f"📝 Created sample text file: {cache_file}")
            print(f"💡 Edit this file with your PDF text content to skip LLMWhisperer")
        except Exception as e:
            print(f"❌ Error creating sample text file: {e}")
    else:
        print(f"📋 Text file already exists: {cache_file}")


def extract_with_pdfplumber_fallback(pdf_path):
    """Fallback extraction using pdfplumber if LLMWhisperer fails"""
    try:
        import pdfplumber
        
        print("🔄 Using pdfplumber as fallback...")
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            print(f"📄 Found {len(pdf.pages)} pages")
            
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n<<<PAGE {page_num + 1}>>>\n"
                    text += page_text
                    
        return text
    except ImportError:
        print("❌ pdfplumber not installed. Run: pip install pdfplumber")
        return None
    except Exception as e:
        print(f"❌ pdfplumber extraction error: {e}")
        return None

def extract_pdf_text(pdf_path, wait_timeout=180, poll_interval=5):
    """Extract text from PDF using LLMWhisperer API (with caching and fallback)"""
    
    # First, try to load from cache
    cached_text = load_cached_text(pdf_path)
    if cached_text:
        return cached_text
    
    # If no cache, extract using LLMWhisperer with key rotation
    print(f"🔄 No cached text found. Extracting from PDF...")
    print(f"🔑 Key Status: {key_manager.get_key_status()}")
    
    whisper_job = None
    client = None
    
    # Try each available API key until one works or all fail
    while key_manager.has_available_keys():
        current_key = key_manager.get_current_key()
        if not current_key:
            break
        
        key_manager.total_attempts += 1
        print(f"🚀 Attempt {key_manager.total_attempts}: Trying LLMWhisperer extraction with API key {key_manager.current_key_index + 1}...")
        
        # Use LLMWhisperer client with current key
        client = LLMWhispererClientV2(api_key=current_key)
        try:
            whisper_job = client.whisper(
                file_path=pdf_path,
                wait_for_completion=True,
                wait_timeout=wait_timeout,
                output_mode="layout_preserving",
                mode="high_quality"
            )
            
            # If we get here, the API call succeeded
            key_manager.mark_key_successful()
            print(f"✅ LLMWhisperer API call successful with key {key_manager.current_key_index + 1}")
            break
            
        except LLMWhispererClientException as e:
            error_message = str(e).lower()
            print(f"❌ Error with API key {key_manager.current_key_index + 1}: {e}")
            
            # Check if this is a quota/limit error (more comprehensive detection)
            quota_keywords = [
                'quota', 'limit', 'exceeded', 'daily', 'usage', 'rate limit',
                'too many requests', '429', 'insufficient', 'exhausted',
                'maximum', 'threshold', 'billing', 'credit', 'subscription'
            ]
            
            if any(keyword in error_message for keyword in quota_keywords):
                if not key_manager.mark_key_failed("Daily/usage limit reached"):
                    print(f"⚠️ Falling back to pdfplumber extraction...")
                    break
                continue
            else:
                # Non-quota error (file issues, network, etc.)
                print(f"❌ Non-quota error encountered: {e}")
                print(f"⚠️ This might be a file or network issue, trying fallback...")
                break
        except Exception as e:
            # Catch any other unexpected errors
            print(f"❌ Unexpected error with API key {key_manager.current_key_index + 1}: {e}")
            
            if not key_manager.mark_key_failed("Unexpected error"):
                print(f"⚠️ All API keys exhausted, trying fallback...")
                break
            continue
    
    # If we have a successful whisper_job, process it
    if whisper_job is not None and client is not None:
        try:
            print(f"📊 Final Key Summary: {key_manager.get_summary()}")
            return process_whisper_job(whisper_job, client, wait_timeout, poll_interval, pdf_path)
        except Exception as e:
            print(f"❌ Error processing whisper job: {e}")
    
    # If all API keys failed or we had errors, try fallback
    print("⚠️ All LLMWhisperer API keys exhausted or failed. Trying pdfplumber fallback...")
    print(f"📊 Final Key Summary: {key_manager.get_summary()}")
    
    text = extract_with_pdfplumber_fallback(pdf_path)
    if text:
        save_extracted_text(pdf_path, text)
        print("✅ Fallback extraction successful")
    else:
        print("❌ Fallback extraction also failed")
    
    return text or ""

def process_whisper_job(whisper_job, client, wait_timeout, poll_interval, pdf_path):
    """Process a whisper job and return the extracted text"""
    
    if whisper_job.get("status") != "processed":
        whisper_hash = whisper_job.get("whisper_hash")
        if not whisper_hash:
            print("❌ No whisper hash received")
            return ""
            
        print(f"⏳ Waiting for processing to complete (hash: {whisper_hash})")
        status = whisper_job
        waited = 0
        while waited < wait_timeout:
            try:
                status = client.whisper_status(whisper_hash=whisper_hash)
                current_status = status.get("status")
                print(f"⏱️ Status after {waited}s: {current_status}")
                
                if current_status == "processed":
                    break
                elif current_status == "failed":
                    print("❌ LLMWhisperer processing failed")
                    return ""
                    
                time.sleep(poll_interval)
                waited += poll_interval
            except LLMWhispererClientException as e:
                print(f"❌ Error checking status: {e}")
                return ""
        
        if status.get("status") != "processed":
            print(f"⏰ Processing timed out after {wait_timeout}s")
            return ""
        
        try:
            print("📥 Retrieving processed text...")
            whisper_job = client.whisper_retrieve(whisper_hash=whisper_hash)
        except LLMWhispererClientException as e:
            print(f"❌ Error retrieving results: {e}")
            return ""

    extraction = whisper_job.get("extraction", {})
    result_text = extraction.get("result_text", "")
    
    if result_text:
        print(f"✅ Text extraction completed! Length: {len(result_text)} characters")
        save_extracted_text(pdf_path, result_text)
        return result_text
    else:
        print("❌ No text extracted from PDF")
        return ""

# =====================
# Step 2: Extraction Functions for Each Statement
# =====================
def extract_table(text, statement_name):
    system_prompt = f"""You are an expert financial data extractor specializing in annual reports.
    
    Your task: Find and extract the "{statement_name}" table from the provided text.
    
    PRIORITY RULES (VERY IMPORTANT):
    1. **QUARTERLY DATA PRIORITY**: If both quarterly and yearly data are available, ALWAYS choose quarterly data (Q1, Q2, Q3, Q4, or quarter-end dates like "31 Mar", "30 Jun", "30 Sep", "31 Dec")
    2. **GROUP vs COMPANY PRIORITY**: If both "Group" and "Company" tables exist for the same statement, ALWAYS choose the "Group" table
    3. **MOST RECENT QUARTER**: When multiple quarters are available, prioritize the most recent quarter
    
    CRITICAL EXTRACTION REQUIREMENTS:
    1. **INCLUDE ALL ROW DESCRIPTIONS**: Always include the full description/name of each line item in the first column
    2. **PRESERVE ITEM HIERARCHY**: Maintain the structure of main items, sub-items, and totals exactly as shown
    3. **COMPLETE LINE ITEMS**: Don't abbreviate or truncate the descriptions of financial statement items
    4. **EXACT COLUMN HEADERS**: Use the original column titles from the document without modification
    5. **ALL NUMERICAL VALUES**: Include every number exactly as shown (including ('000) notation)
    6. **PROPER FORMATTING**: Create a clean markdown table but preserve all original content
    
    WHAT TO INCLUDE:
    ✅ Full line item descriptions (e.g., "Revenue", "Cost of goods sold", "Gross profit", etc.)
    ✅ All numerical values in their original format
    ✅ Sub-totals and totals with proper hierarchy
    ✅ Notes and references attached to line items
    ✅ Original column headers with dates and units
    ✅ All rows including zeros and blank entries
    
    WHAT TO AVOID:
    ❌ Empty columns that are just separators (|, ---, spaces only)
    ❌ Abbreviating or shortening line item descriptions
    ❌ Modifying numerical values or formats
    ❌ Changing column header names
    ❌ Omitting any rows or data
    
    TABLE SELECTION LOGIC:
    - Search for tables with "Group" in the title first, then "Company" as fallback
    - Look for quarterly dates (Mar, Jun, Sep, Dec) before annual dates
    - Prioritize tables with "Q1", "Q2", "Q3", "Q4" indicators
    - Choose tables with quarter-end dates over year-end dates
    
    EXAMPLE FORMAT:
    | Line Item Description | 2024 Rs.'000 | 2023 Rs.'000 |
    |----------------------|--------------|--------------|
    | Revenue              | 150,000      | 140,000      |
    | Cost of sales        | (90,000)     | (85,000)     |
    | Gross profit         | 60,000       | 55,000       |
    
    QUALITY CHECKS:
    - Every row has a meaningful description in the first column
    - All numerical values are preserved with original formatting
    - Column headers match the source document exactly
    - Hierarchical structure is maintained (main items, sub-items, totals)
    - Group table selected over Company table when both exist
    - Quarterly data selected over annual data when both exist
    
    Return ONLY the clean markdown table with complete descriptions and original headers. No explanations, no extra text."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text}
    ]
    return call_openrouter(messages)

def extract_profit_or_loss(text):
    # Try Statement of Profit or Loss first, then fallback to Statement of Income
    result = extract_table(text, "STATEMENT OF PROFIT OR LOSS")
    if not result or "No table found" in result or len(result.strip()) < 100:
        print("📋 Statement of Profit or Loss not found, trying Statement of Income...")
        result = extract_table(text, "STATEMENT OF INCOME")
    return result

def extract_comprehensive_income(text):
    return extract_table(text, "STATEMENT OF COMPREHENSIVE INCOME")

def extract_financial_position(text):
    return extract_table(text, "STATEMENT OF FINANCIAL POSITION")

def extract_changes_in_equity(text):
    """Special handling for STATEMENT OF CHANGES IN EQUITY with enhanced row descriptions"""
    system_prompt = f"""You are an expert financial data extractor specializing in annual reports.
    
    Your task: Find and extract the "STATEMENT OF CHANGES IN EQUITY" table from the provided text.
    
    CRITICAL REQUIREMENTS FOR CHANGES IN EQUITY:
    1. **INCLUDE ALL ROW DESCRIPTIONS**: This is MANDATORY for equity statements
    2. **COMPLETE EQUITY COMPONENT NAMES**: Include full names like:
       - "Stated Capital" or "Share Capital"
       - "ESOP Reserve" or "Employee Share Option Plan Reserve"
       - "General Reserve" or "Statutory Reserve"
       - "Retained Earnings" or "Accumulated Profits"
       - "Other Reserves" or "Fair Value Reserve"
       - "Total Equity"
    3. **MOVEMENT DESCRIPTIONS**: Include all movement types like:
       - "Balance at beginning of period"
       - "Issue of shares" or "Rights issue"
       - "Transfer to reserves"
       - "Dividend paid"
       - "Profit for the period"
       - "Other comprehensive income"
       - "Balance at end of period"
    
    PRIORITY RULES (VERY IMPORTANT):
    1. **QUARTERLY DATA PRIORITY**: Choose quarterly data over annual data
    2. **GROUP vs COMPANY PRIORITY**: Choose "Group" table over "Company" table
    3. **MOST RECENT QUARTER**: Prioritize the most recent quarter
    
    FORMAT REQUIREMENTS:
    - First column MUST contain complete descriptions of equity components and movements
    - Include ALL numerical columns with original headers
    - Preserve exact column titles (dates, currency notations)
    - Maintain hierarchical structure of equity movements
    
    EXAMPLE FORMAT:
    | Equity Component/Movement | As at 31 Mar 2025 Rs.'000 | As at 31 Dec 2024 Rs.'000 |
    |---------------------------|----------------------------|----------------------------|
    | Stated Capital            | 2,500,000                  | 2,500,000                  |
    | Balance at beginning      | 2,500,000                  | 2,400,000                  |
    | Issue of shares           | -                          | 100,000                    |
    | Balance at end            | 2,500,000                  | 2,500,000                  |
    | ESOP Reserve              | 45,000                     | 40,000                     |
    | Retained Earnings         | 1,200,000                  | 1,100,000                  |
    | Total Equity              | 3,745,000                  | 3,640,000                  |
    
    QUALITY CHECKS:
    - Every row has a meaningful, complete description
    - All equity components are clearly identified
    - All movements/transactions are properly described
    - No abbreviated or missing row descriptions
    - Group table selected over Company table when both exist
    - Quarterly data selected over annual data when both exist
    
    Return ONLY the clean markdown table with complete equity descriptions. No explanations, no extra text."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text}
    ]
    return call_openrouter(messages)

def extract_cash_flows(text):
    return extract_table(text, "STATEMENT OF CASH FLOWS")

# Explanatory notes extraction removed as per user request

# =====================
# Step 3: Save Multiple Sheets
# =====================
def is_ratio_or_percentage_column(col_name):
    """Check if a column contains ratios or percentages that shouldn't have zeros added"""
    col_lower = str(col_name).lower()
    ratio_indicators = [
        '%', 'percent', 'percentage', 'ratio', 'rate', 'times', 'x',
        'eps', 'earnings per share', 'p/e', 'price to earnings',
        'debt to equity', 'current ratio', 'quick ratio', 'roa', 'roe',
        'margin', 'yield', 'coverage', 'turnover', 'multiple'
    ]
    return any(indicator in col_lower for indicator in ratio_indicators)

# ('000) value conversion removed as per user request

def clean_dataframe(df):
    """Clean the dataframe to remove NaN columns and improve data quality"""
    # Remove completely empty columns
    df = df.dropna(axis=1, how='all')
    
    # Remove columns that are just separators (contain only dashes, pipes, spaces)
    cols_to_drop = []
    for col in df.columns:
        if df[col].astype(str).str.strip().str.match(r'^[-|\s]*$').all():
            cols_to_drop.append(col)
    df = df.drop(columns=cols_to_drop)
    
    # Clean column names
    df.columns = [str(col).strip().replace('Unnamed:', '') for col in df.columns]
    df.columns = [col for col in df.columns if not col.startswith('Unnamed')]
    
    # Remove rows that are completely empty or just separators
    df = df[~df.astype(str).apply(lambda x: x.str.strip().str.match(r'^[-|\s]*$')).all(axis=1)]
    
    # Replace various forms of empty values with empty string, but PRESERVE dashes
    # Dashes should be kept as dashes, not replaced with empty strings
    df = df.replace(['nan', 'NaN', 'None'], '')
    # Note: We intentionally do NOT replace dashes here to preserve them in the data
    
    return df

def markdown_to_df(md_table):
    try:
        # First, clean the markdown table text
        lines = md_table.strip().split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Skip separator lines that are just dashes and pipes
            if line.strip() and not line.strip().replace('-', '').replace('|', '').replace(' ', ''):
                continue
            cleaned_lines.append(line)
        
        cleaned_md = '\n'.join(cleaned_lines)
        
        df = pd.read_table(StringIO(cleaned_md), sep="|", engine="python", header=0, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        
        # Remove unnamed/empty columns
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        df = df.loc[:, df.columns != ""]
        
        # Clean each column
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()
        
        # Apply additional cleaning
        df = clean_dataframe(df)
        
        return df
    except Exception as e:
        print("⚠️ Could not parse markdown to DataFrame:", e)
        print("Raw markdown content:", md_table[:500] + "..." if len(md_table) > 500 else md_table)
        return pd.DataFrame({"data": [md_table]})

def apply_excel_formatting(worksheet, df):
    """Apply bold yellow formatting to headers and adjust column widths"""
    # Define styles
    header_font = Font(bold=True, color="000000")  # Black text
    header_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")  # Yellow background
    header_alignment = Alignment(horizontal="center", vertical="center")
    
    # Apply formatting to header row
    for col_num, column in enumerate(df.columns, 1):
        cell = worksheet.cell(row=1, column=col_num)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
    
    # Auto-adjust column widths
    for column in worksheet.columns:
        max_length = 0
        column_letter = column[0].column_letter
        
        for cell in column:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        
        adjusted_width = min(max_length + 2, 50)  # Cap at 50 characters
        worksheet.column_dimensions[column_letter].width = adjusted_width

def save_all_to_excel(tables_dict, filename="PrimaryStatements.xlsx", sop_metrics=None, sop_source_terms=None, sop_calculations=None):
    """Save all tables to Excel with proper formatting"""
    # Ensure the Excel_Statements directory exists
    os.makedirs("Excel_Statements", exist_ok=True)
    
    # If filename doesn't include the folder path, add it
    if not filename.startswith("Excel_Statements"):
        filename = os.path.join("Excel_Statements", filename)
    
    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        # Save financial statement tables
        for sheet, content in tables_dict.items():
            sheet_name = sheet[:30]  # Excel sheet name limit
            
            # Process financial statement tables
            df = markdown_to_df(content)
            
            if not df.empty and len(df.columns) > 0:
                # Save to Excel
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                
                # Get the worksheet and apply formatting
                worksheet = writer.sheets[sheet_name]
                apply_excel_formatting(worksheet, df)
            else:
                # Fallback for problematic tables
                fallback_df = pd.DataFrame({"Raw Data": [content]})
                fallback_df.to_excel(writer, sheet_name=sheet_name, index=False)
                worksheet = writer.sheets[sheet_name]
                apply_excel_formatting(worksheet, fallback_df)
        
        # Add SOP metrics sheet if provided (optional)
        if sop_metrics and sop_source_terms and sop_calculations:
            # Create dataframe with four columns: Metric, Value, Source Term, Calculation Details
            sop_data = []
            for metric in sop_metrics.keys():
                sop_data.append({
                    "Metric": metric,
                    "Value": f"{sop_metrics[metric]:,.2f}" if isinstance(sop_metrics[metric], (int, float)) else str(sop_metrics[metric]),
                    "Source Term": sop_source_terms.get(metric, "Not tracked"),
                    "Calculation Details": sop_calculations.get(metric, "Not tracked")
                })
            
            sop_df = pd.DataFrame(sop_data)
            
            # Save SOP sheet
            sop_df.to_excel(writer, sheet_name="SOP_Metrics", index=False)
            worksheet = writer.sheets["SOP_Metrics"]
            apply_excel_formatting(worksheet, sop_df)
            
            print(f"✅ Added SOP Metrics sheet with {len(sop_metrics)} metrics and tracking columns")
    
    print(f"✅ Excel file saved as: {filename}")
    return filename

# =====================
# Step 4: SOP (Standard Operating Procedures) Calculations
# =====================

def clean_numeric_value(value):
    """Clean and convert a value to numeric, handling various formats"""
    if pd.isna(value) or value == '' or value == 'nan':
        return 0.0
    
    # Convert to string and clean
    str_value = str(value).strip()
    
    # Skip percentage values (contain %)
    if '%' in str_value:
        return 0.0
    
    # Handle dashes - return a special value to indicate dash should be preserved
    if str_value in ['-', '--', '---']:
        return 'DASH'  # Special marker to indicate dash should be preserved
    
    # Remove asterisks and other formatting
    str_value = str_value.replace('*', '').replace(',', '')
    
    # Handle negative values in parentheses
    if str_value.startswith('(') and str_value.endswith(')'):
        str_value = '-' + str_value[1:-1]
    
    # Extract only numbers and decimal points and minus signs
    str_value = re.sub(r'[^\d.-]', '', str_value)
    
    # Remove multiple decimal points (keep only the first one)
    parts = str_value.split('.')
    if len(parts) > 2:
        str_value = parts[0] + '.' + ''.join(parts[1:])
    
    try:
        return float(str_value)
    except:
        return 0.0

def find_value_in_dataframes(search_terms, dataframes, exact_match=False):
    """Find a value by searching for terms in the first column of dataframes
    Priority: Latest quarter GROUP table values over annual or company values
    Returns: (value, source_term_found)"""
    
    best_value = 0.0
    best_priority = -1
    best_source_term = ""
    
    for df in dataframes:
        if df.empty or len(df.columns) < 2:
            continue
            
        first_col = df.iloc[:, 0].astype(str).str.lower()
        
        # Check column headers to determine priority
        # Priority scoring: Quarter Group > Quarter Company > Annual Group > Annual Company
        priority_score = 0
        column_headers = ' '.join([str(col).lower() for col in df.columns])
        
        # Check for quarterly data (higher priority)
        quarter_indicators = ['mar', 'jun', 'sep', 'dec', 'q1', 'q2', 'q3', 'q4', '31 mar', '30 jun', '30 sep', '31 dec']
        if any(indicator in column_headers for indicator in quarter_indicators):
            priority_score += 20
        
        # Check for Group vs Company (Group has higher priority)
        if 'group' in column_headers:
            priority_score += 10
        elif 'company' in column_headers:
            priority_score += 5
        
        # Find the rightmost column (most recent period) - higher priority
        rightmost_col_index = len(df.columns) - 1
        priority_score += rightmost_col_index
        
        for term in search_terms:
            term_lower = term.lower()
            
            if exact_match:
                matches = first_col == term_lower
            else:
                matches = first_col.str.contains(term_lower, na=False)
            
            if matches.any():
                matched_row = df[matches].iloc[0]
                actual_term_found = matched_row.iloc[0]  # Store the actual term found
                
                # Get values from columns - ALWAYS prioritize the LATEST/MOST RECENT column
                # Look for date columns and prioritize 2025 > 2024, Q4 > Q3, etc.
                best_col_value = 0.0
                best_col_priority = -1
                
                for i in range(1, len(matched_row)):
                    col_header = str(df.columns[i]).lower()
                    
                    # Skip percentage, change, and ratio columns
                    if any(skip_word in col_header for skip_word in ['%', 'change', 'ratio', 'growth']):
                        continue
                    
                    val = clean_numeric_value(matched_row.iloc[i])
                    
                    # Handle dash marker - if we find a dash, preserve it and don't look further
                    if val == 'DASH':
                        best_col_value = '-'  # Return the actual dash
                        best_col_priority = float('inf')  # Highest priority to preserve dash
                        break  # Stop looking at other columns when we find a dash
                    
                    if val != 0 or str(matched_row.iloc[i]).strip() in ['0', '0.0']:
                        # Determine column priority based on dates
                        col_priority = 0
                        
                        # Higher priority for more recent years
                        if '2025' in col_header:
                            col_priority += 1000
                        elif '2024' in col_header:
                            col_priority += 500
                        elif '2023' in col_header:
                            col_priority += 100
                        
                        # Higher priority for more recent quarters/months
                        if any(recent in col_header for recent in ['mar 2025', 'q1 2025', '31 mar 2025']):
                            col_priority += 2000
                        elif any(recent in col_header for recent in ['dec 2024', 'q4 2024', '31 dec 2024']):
                            col_priority += 1500
                        
                        # Use leftmost position as tiebreaker (usually more recent)
                        col_priority += (100 - i)  # Earlier columns get higher priority
                        
                        if col_priority > best_col_priority:
                            best_col_value = val
                            best_col_priority = col_priority
                
                if best_col_value != 0 or best_col_value == '-':
                    current_priority = priority_score + best_col_priority
                    
                    if current_priority > best_priority:
                        best_value = best_col_value
                        best_priority = current_priority
                        best_source_term = actual_term_found
    
    return best_value, best_source_term

def calculate_revenue_components(dataframes):
    """Calculate Revenue from income components. Handle gains/losses correctly:
    ADD: Financing Income + Net Fee and Commission Income + Net Trading Income + Net Other Operating Income
    SUBTRACT: Net Losses from Financial Investments and Derecognition (if they are losses in brackets)"""
    
    print("  🔧 Calculating Revenue from components:")
    
    # Components to ADD (positive income)
    add_components = [
        ['financing income'],
        ['net fee and commission income'], 
        ['net trading income'],
        ['net other operating income']
    ]
    
    # Components that could be gains OR losses (check sign)
    gain_loss_components = [
        ['net gains / (losses) from financial investments at fair value through profit or loss', 'net gains from financial investments'],
        ['net gains / (losses) from derecognition of financial assets', 'net gains from derecognition']
    ]
    
    total_revenue = 0.0
    found_components = []
    
    # Add the positive income components
    for component_terms in add_components:
        value, source_term = find_value_in_dataframes(component_terms, dataframes)
        if value != 0:
            total_revenue += value
            found_components.append(f"{component_terms[0]}: +{value:,.0f}")
            print(f"    + {component_terms[0]}: +{value:,.2f} (from: {source_term})")
        else:
            print(f"    - {component_terms[0]}: Not found")
    
    # Handle gain/loss components (check if they're gains or losses)
    for component_terms in gain_loss_components:
        value, source_term = find_value_in_dataframes(component_terms, dataframes)
        if value != 0:
            # If it's a negative value (loss), subtract it from revenue
            # If it's positive (gain), add it to revenue
            if value < 0:
                total_revenue += value  # Adding a negative number = subtraction
                found_components.append(f"{component_terms[0]}: {value:,.0f} (LOSS)")
                print(f"    - {component_terms[0]}: {value:,.2f} (LOSS - from: {source_term})")
            else:
                total_revenue += value
                found_components.append(f"{component_terms[0]}: +{value:,.0f} (GAIN)")
                print(f"    + {component_terms[0]}: +{value:,.2f} (GAIN - from: {source_term})")
        else:
            print(f"    - {component_terms[0]}: Not found")
    
    return total_revenue, found_components

def calculate_net_change_in_cash(dataframes):
    """Calculate Net Change in Cash"""
    operating, _ = find_value_in_dataframes(['net cash from operating activities', 'cash from operating'], dataframes)
    investing, _ = find_value_in_dataframes(['net cash from investing activities', 'cash from investing'], dataframes)
    financing, _ = find_value_in_dataframes(['net cash from financing activities', 'cash from financing'], dataframes)
    
    return operating + investing + financing

def calculate_enterprise_value(dataframes, market_cap=0):
    """Calculate Enterprise Value (Market Cap + Total Debt - Cash)"""
    total_debt, _ = find_value_in_dataframes(['total debt', 'total borrowings', 'debt'], dataframes)
    cash, _ = find_value_in_dataframes(['cash and cash equivalents', 'cash'], dataframes)
    
    return market_cap + total_debt - cash

def calculate_tax_rate(dataframes):
    """Calculate Tax Rate ((Total Tax Paid/Total Income)*100)"""
    tax_paid, _ = find_value_in_dataframes(['tax expense', 'income tax', 'taxation'], dataframes)
    total_income, _ = find_value_in_dataframes(['total income', 'gross income', 'revenue'], dataframes)
    
    if total_income != 0:
        return (tax_paid / total_income) * 100
    return 0.0

def calculate_effective_tax_rate(dataframes):
    """Calculate Effective Tax Rate ((Income Tax Expense/EBT)*100)"""
    tax_expense, _ = find_value_in_dataframes(['income tax expense', 'tax expense', 'taxation'], dataframes)
    ebt, _ = find_value_in_dataframes(['profit before tax', 'earnings before tax', 'profit before taxation'], dataframes)
    
    if ebt != 0:
        return (tax_expense / ebt) * 100
    return 0.0

def calculate_capital_expenditure(dataframes):
    """Calculate Capital Expenditure (Acquisition of PPE + Intangible Assets)"""
    ppe_acquisition, _ = find_value_in_dataframes(['acquisition of property', 'purchase of property', 'additions to property'], dataframes)
    intangible_acquisition, _ = find_value_in_dataframes(['acquisition of intangible', 'purchase of intangible', 'additions to intangible'], dataframes)
    
    return abs(ppe_acquisition) + abs(intangible_acquisition)  # Usually negative in cash flow, so take absolute

def extract_sop_metrics(tables_dict, extracted_text=""):
    """Extract and calculate all SOP metrics from the financial statements
    Three-tier approach: 1) Direct from Excel, 2) Calculations, 3) Text search"""
    
    # Convert markdown tables to dataframes
    dataframes = []
    for sheet_name, content in tables_dict.items():
        df = markdown_to_df(content)
        if not df.empty:
            dataframes.append(df)
    
    print("🔍 Starting SOP metrics extraction...")
    
    # Initialize SOP metrics dictionary with tracking
    sop_metrics = {}
    sop_source_terms = {}  # Track what term was actually found
    sop_calculations = {}  # Track calculation details
    
    # =====================
    # TIER 1: DIRECT EXTRACTIONS FROM EXCEL (Group Quarter End Priority)
    # =====================
    print("📊 Tier 1: Direct extractions from Excel tables...")
    
    # Mapping: SOP Metric Name -> Search Terms (based on what to search for)
    direct_sop_mapping = {
        # 2: Gross Profit -> Search for "Net Operating Income"
        'Gross Profit': ['net operating income'],
        
        # 3: Net Operating Income -> Search for "Net Operating Income" 
        'Net Operating Income': ['net operating income'],
        
        # 4: Net Profit -> Search for "Profit for the Period"
        'Net Profit': ['profit for the period'],
        
        # 5: Profit for the Period -> Search for "Profit for the Period"
        'Profit for the Period': ['profit for the period'],
        
        # 6: Operating Profit -> Search for "Operating Profit"
        'Operating Profit': ['operating profit'],
        
        # 7: Operating Profit Before VAT... -> Search for the full term
        'Operating Profit Before VAT on Financial Services and Social Security Contribution Levy': ['operating profit before vat on financial services and social security contribution levy'],
        
        # 8-9: Profit Before Tax -> Search for "Profit Before Tax"
        'Profit Before Tax': ['profit before tax'],
        
        # 10: Taxation -> Search for "Tax expense"
        'Taxation': ['tax expense'],
        
        # 11-12: Interest Expense/Income -> Will be set to 0
        'Interest Expense': ['interest expense'],
        'Interest Income': ['interest income'],
        
        # 13: EPS -> Search for "Earnings Per Share - Basic / Diluted (in Rs.)"
        'Eps': ['earnings per share - basic / diluted (in rs.)', 'earnings per share'],
        
        # 14-15: Balance Sheet Items  
        'Total Assets': ['total assets'],
        'Total Liabilities': ['total liabilities'],
        
        # 16: Book Value -> Search for "Net Asset Value per Ordinary Share"
        'Book Value': ['net asset value per ordinary share'],
        
        # 17: Fixed Assets -> Search for "Property, Plant, Equipment And Right-of-Use Assets"
        'Fixed Assets': ['property, plant, equipment and right-of-use assets'],
        
        # 18: Cash -> Search for "Cash and Cash Equivalents"
        'Cash': ['cash and cash equivalents'],
        
        # 19-20: Current Assets/Liabilities -> Will be set to 0
        'Total Current Assets': ['total current assets'],
        'Total Current Liabilities': ['total current liabilities'],
        
        # 21: Total Equity -> Search for "Total Equity"
        'Total Equity': ['total equity'],
        
        # 22: Inventories -> Will be set to 0
        'Inventories': ['inventories'],
        
        # 23: Trade Receivables -> Search for "Financial Assets at Amortized Cost..."
        'Trade Receivables': ['financial assets at amortized cost - financing and receivables to other customers'],
        
        # 24: Trade Payables -> Will be set to 0
        'Trade Payables': ['trade payables'],
        
        # 25: Total Debt -> Will be set to 0
        'Total Debt': ['total debt'],
        
        # 26-28: Cash Flow Items -> Search for "Net Cash From / (Used In)..."
        'Cash From Operating Activities': ['net cash from / (used in) operating activities'],
        'Cash From Investing Activities': ['net cash from / (used in) investing activities'], 
        'Cash From Financing Activities': ['net cash from / (used in) financing activities'],
        
        # 29: Depreciation -> Search for "Depreciation and Amortization..."
        'Depreciation': ['depreciation and amortization of property, plant, equipment and right-of-use assets', 'depreciation of property, plant and equipment'],
        
        # 30: Amortization -> Will be set to 0
        'Amortization': ['amortization'],
        
        # 32-33: Market Data -> Search for exact terms
        'Share Price': ['last traded price'],
        'Total Number of Issued Shares': ['total number of shares']
    }
    
    # 1: Revenue - CALCULATED from components
    print("  🔧 Calculating Revenue (1st priority):")
    revenue, revenue_components = calculate_revenue_components(dataframes)
    sop_metrics['Revenue'] = revenue
    sop_source_terms['Revenue'] = "Calculated from components"
    sop_calculations['Revenue'] = " + ".join(revenue_components) if revenue_components else "No components found"
    print(f"  ✅ Revenue (calculated): {revenue:,.2f}")
    
    # Extract all other direct metrics
    for sop_name, search_terms in direct_sop_mapping.items():
        value, source_term = find_value_in_dataframes(search_terms, dataframes)
        sop_metrics[sop_name] = value
        sop_source_terms[sop_name] = source_term if source_term else "Not found"
        sop_calculations[sop_name] = "Direct extraction"
        
        if value != 0:
            print(f"  ✅ {sop_name}: {value:,.2f} (from: {source_term})")
        else:
            print(f"  ❌ {sop_name}: Not found directly")
    
    # =====================
    # TIER 2: CALCULATED METRICS FROM COMBINED VALUES
    # =====================
    print("\n🧮 Tier 2: Calculated metrics from combined values...")
    
    # Note: Fixed Assets and Total Debt are now extracted directly from the mapping above
    # Fixed Assets = 'Property, Plant, Equipment And Right-of-Use Assets' (direct extraction)
    # Total Debt = 0 (as specified by user)
    
    # 31: Capital Expenditure = Acquisition of Property, Plant & Equipment + Acquisition of Intangible Assets
    capex_components = [
        'acquisition of property, plant & equipment',
        'acquisition of intangible assets'
    ]
    capital_expenditure = 0.0
    print("  🔧 Calculating Capital Expenditure (OUTFLOW):")
    capex_details = []
    for component in capex_components:
        value, source_term = find_value_in_dataframes([component], dataframes)
        if value != 0:
            capital_expenditure += abs(value)  # Make positive (usually negative in cash flow)
            capex_details.append(f"{component}: {abs(value):,.2f}")
            print(f"    + {component}: {abs(value):,.2f} (from: {source_term})")
    
    if capital_expenditure == 0:
        # Fallback search for capital expenditure terms
        capex_terms = ['capital expenditure', 'additions to property', 'purchase of property', 'acquisition of property']
        for term in capex_terms:
            value, source_term = find_value_in_dataframes([term], dataframes)
            if value != 0:
                capital_expenditure = abs(value)
                capex_details.append(f"{term}: {capital_expenditure:,.2f}")
                print(f"    + {term} (fallback): {capital_expenditure:,.2f} (from: {source_term})")
                break
    
    sop_metrics['Capital Expenditure (OUTFLOW)'] = capital_expenditure
    sop_source_terms['Capital Expenditure (OUTFLOW)'] = "Calculated from components"
    sop_calculations['Capital Expenditure (OUTFLOW)'] = " + ".join(capex_details) if capex_details else "No components found"
    print(f"  ✅ Capital Expenditure (calculated): {capital_expenditure:,.2f}")
    
    # 32: Net Borrowings = 0 (as specified by user)
    net_borrowings = 0.0
    sop_metrics['Net Borrowings'] = net_borrowings
    sop_source_terms['Net Borrowings'] = "Set to 0 as specified"
    sop_calculations['Net Borrowings'] = "User specified as 0"
    print(f"  ✅ Net Borrowings (set to 0 as specified): {net_borrowings:,.2f}")
    
    # Set other metrics marked as 0 by user
    zero_metrics = {
        'Interest Expense': 0.0,
        'Interest Income': 0.0, 
        'Total Current Assets': 0.0,
        'Total Current Liabilities': 0.0,
        'Inventories': 0.0,
        'Trade Payables': 0.0,
        'Total Debt': 0.0,
        'Amortization': 0.0
    }
    
    print("  🔧 Setting specified zero metrics:")
    for metric_name, zero_value in zero_metrics.items():
        # Only override if we didn't find a value
        if sop_metrics.get(metric_name, 0) == 0:
            sop_metrics[metric_name] = zero_value
            sop_source_terms[metric_name] = "Set to 0 as specified"
            sop_calculations[metric_name] = "User specified as 0"
            print(f"    = {metric_name}: {zero_value} (as specified)")
    
    # 31: Net Change in Cash = Operating + Investing + Financing
    operating_cash = sop_metrics.get('Cash From Operating Activities', 0)
    investing_cash = sop_metrics.get('Cash From Investing Activities', 0)
    financing_cash = sop_metrics.get('Cash From Financing Activities', 0)
    net_change_cash = operating_cash + investing_cash + financing_cash
    sop_metrics['Net Change In Cash'] = net_change_cash
    sop_source_terms['Net Change In Cash'] = "Calculated from cash flows"
    sop_calculations['Net Change In Cash'] = f"{operating_cash:,.2f} + {investing_cash:,.2f} + {financing_cash:,.2f} = {net_change_cash:,.2f}"
    print(f"  ✅ Net Change In Cash: {operating_cash:,.2f} + {investing_cash:,.2f} + {financing_cash:,.2f} = {net_change_cash:,.2f}")
    
    # Market Capitalization = Shares × Price
    shares = sop_metrics.get('Total Number of Issued Shares', 0)
    price = sop_metrics.get('Share Price', 0)
    market_cap = shares * price
    sop_metrics['Market Capitalization'] = market_cap
    sop_source_terms['Market Capitalization'] = "Calculated from shares and price"
    sop_calculations['Market Capitalization'] = f"{shares:,.0f} × {price:.2f} = {market_cap:,.2f}"
    print(f"  ✅ Market Capitalization: {shares:,.0f} × {price:.2f} = {market_cap:,.2f}")
    
    # 34: Enterprise Value = Market Cap + Total Debt - Cash (Total Debt = 0 as specified)
    cash = sop_metrics.get('Cash', 0)
    total_debt = sop_metrics.get('Total Debt', 0)  # This will be 0
    enterprise_value = market_cap + total_debt - cash
    sop_metrics['Enterprise Value EV'] = enterprise_value
    sop_source_terms['Enterprise Value EV'] = "Calculated from market cap, debt, and cash"
    sop_calculations['Enterprise Value EV'] = f"{market_cap:,.2f} + {total_debt:,.2f} - {cash:,.2f} = {enterprise_value:,.2f}"
    print(f"  ✅ Enterprise Value: {market_cap:,.2f} + {total_debt:,.2f} - {cash:,.2f} = {enterprise_value:,.2f}")
    
    # 33: Tax Rate = (Tax Expense / Total Income) × 100
    tax_expense = sop_metrics.get('Taxation', 0)
    revenue = sop_metrics.get('Revenue', 0)
    if revenue != 0:
        tax_rate = (abs(tax_expense) / revenue) * 100
    else:
        tax_rate = 0.0
    sop_metrics['Tax Rate'] = tax_rate
    sop_source_terms['Tax Rate'] = "Calculated from tax expense and revenue"
    sop_calculations['Tax Rate'] = f"({abs(tax_expense):,.2f} / {revenue:,.2f}) × 100 = {tax_rate:.2f}%"
    print(f"  ✅ Tax Rate: ({abs(tax_expense):,.2f} / {revenue:,.2f}) × 100 = {tax_rate:.2f}%")
    
    # 34: Effective Tax Rate = (Tax Expense / EBT) × 100
    profit_before_tax = sop_metrics.get('Profit Before Tax', 0)
    if profit_before_tax != 0:
        effective_tax_rate = (abs(tax_expense) / profit_before_tax) * 100
    else:
        effective_tax_rate = 0.0
    sop_metrics['Effective Tax Rate'] = effective_tax_rate
    sop_source_terms['Effective Tax Rate'] = "Calculated from tax expense and EBT"
    sop_calculations['Effective Tax Rate'] = f"({abs(tax_expense):,.2f} / {profit_before_tax:,.2f}) × 100 = {effective_tax_rate:.2f}%"
    print(f"  ✅ Effective Tax Rate: ({abs(tax_expense):,.2f} / {profit_before_tax:,.2f}) × 100 = {effective_tax_rate:.2f}%")
    
    # =====================
    # TIER 3: TEXT FILE SEARCH FOR MISSING METRICS
    # =====================
    print("\n📄 Tier 3: Searching text file for missing metrics...")
    
    missing_metrics = []
    for sop_name, value in sop_metrics.items():
        if value == 0:
            missing_metrics.append(sop_name)
    
    if missing_metrics and extracted_text:
        print(f"🔍 Searching text for {len(missing_metrics)} missing metrics...")
        
        # Text search patterns for missing metrics
        text_search_patterns = {
            'Revenue': [r'revenue\s+from\s+contracts\s+with\s+customers[\s\S]*?(\d+(?:,\d{3})*(?:\.\d+)?)', 
                       r'total\s+revenue[\s\S]*?(\d+(?:,\d{3})*(?:\.\d+)?)'],
            'Gross Profit': [r'gross\s+profit[\s\S]*?(\d+(?:,\d{3})*(?:\.\d+)?)'],
            'Share Price': [r'last\s+traded\s+price.*?(\d+(?:\.\d+)?)', r'share\s+price.*?(\d+(?:\.\d+)?)'],
            'Total Number of Issued Shares': [r'(?:total\s+)?(?:number\s+of\s+)?(?:issued\s+)?shares.*?(\d+(?:,\d{3})*)', 
                                             r'no\.?\s+of\s+shares.*?(\d+(?:,\d{3})*)']
        }
        
        for metric in missing_metrics:
            if metric in text_search_patterns:
                patterns = text_search_patterns[metric]
                for pattern in patterns:
                    matches = re.findall(pattern, extracted_text, re.IGNORECASE | re.DOTALL)
                    if matches:
                        try:
                            # Clean and convert the first match
                            value_str = matches[0].replace(',', '')
                            value = float(value_str)
                            sop_metrics[metric] = value
                            print(f"  ✅ {metric} (from text): {value:,.2f}")
                            break
                        except:
                            continue
                if sop_metrics[metric] == 0:
                    print(f"  ❌ {metric}: Still not found in text")
    
    print(f"\n📋 SOP Extraction Summary:")
    print(f"  📊 Total metrics processed: {len(sop_metrics)}")
    found_count = sum(1 for v in sop_metrics.values() if v != 0)
    print(f"  ✅ Metrics found: {found_count}")
    print(f"  ❌ Metrics missing: {len(sop_metrics) - found_count}")
    
    return sop_metrics, sop_source_terms, sop_calculations

def extract_fallback_sops(dataframes, extracted_text=""):
    """Extract basic SOPs using knowledge when no company-specific config is available"""
    print("🔧 Extracting fallback SOPs using financial knowledge...")
    
    sop_metrics = {}
    sop_source_terms = {}
    sop_calculations = {}
    
    # Define basic SOP search terms based on common financial statement patterns
    basic_sops = {
        'Revenue': [
            'revenue', 'total revenue', 'income', 'total income', 'sales', 'turnover',
            'interest income', 'fee income', 'commission income', 'trading income'
        ],
        'Gross Profit': [
            'gross profit', 'gross income', 'net operating income', 'operating income'
        ],
        'Net Profit': [
            'net profit', 'profit for the period', 'profit for the year', 'net income',
            'profit/(loss) for the period', 'net earnings'
        ],
        'Operating Profit': [
            'operating profit', 'operating income', 'operating earnings', 'ebit',
            'operating profit before tax', 'operating profit before vat'
        ],
        'Profit Before Tax': [
            'profit before tax', 'earnings before tax', 'profit before taxation',
            'profit/ (loss) before income tax', 'pre-tax profit'
        ],
        'Taxation': [
            'taxation', 'tax expense', 'income tax', 'income tax expense', 'tax provision'
        ],
        'Total Assets': [
            'total assets', 'assets total'
        ],
        'Total Liabilities': [
            'total liabilities', 'liabilities total'
        ],
        'Cash': [
            'cash', 'cash and cash equivalents', 'cash equivalents'
        ],
        'Share Price': [
            'share price', 'price per share', 'market price', 'last traded',
            'market price of ordinary share', 'stock price'
        ],
        'Total Number of Issued Shares': [
            'total number of issued shares', 'number of shares', 'ordinary shares',
            'number of ordinary shares', 'issued shares'
        ],
        'Eps': [
            'earnings per share', 'eps', 'basic earnings per share', 'earning per share'
        ],
        'Book Value': [
            'book value', 'net asset value per share', 'net asset value per ordinary share'
        ]
    }
    
    # Use the enhanced find_value_in_dataframes from SOPEngine
    from sop_engine import SOPEngine
    temp_engine = SOPEngine()
    
    for sop_name, search_terms in basic_sops.items():
        print(f"🔍 Searching for {sop_name}...")
        value, source_term = temp_engine.find_value_in_dataframes(search_terms, dataframes)
        
        sop_metrics[sop_name] = value
        sop_source_terms[sop_name] = source_term if source_term else "Not found"
        sop_calculations[sop_name] = "Direct extraction from financial statements"
        
        if value != 0:
            print(f"  ✅ Found: {value:,.2f} (from: {source_term})")
        else:
            print(f"  ❌ Not found")
    
    # Calculate some basic derived metrics
    print("\n🧮 Calculating derived metrics...")
    
    # Market Capitalization = Share Price × Total Number of Issued Shares
    share_price = sop_metrics.get('Share Price', 0)
    total_shares = sop_metrics.get('Total Number of Issued Shares', 0)
    if share_price > 0 and total_shares > 0:
        market_cap = share_price * total_shares
        sop_metrics['Market Capitalization'] = market_cap
        sop_source_terms['Market Capitalization'] = "Calculated from share price and shares"
        sop_calculations['Market Capitalization'] = f"{share_price:,.2f} × {total_shares:,.0f} = {market_cap:,.2f}"
        print(f"  ✅ Market Capitalization: {market_cap:,.2f}")
    
    # Tax Rate = (Taxation / Revenue) × 100
    taxation = sop_metrics.get('Taxation', 0)
    revenue = sop_metrics.get('Revenue', 0)
    if taxation != 0 and revenue != 0:
        tax_rate = (abs(taxation) / revenue) * 100
        sop_metrics['Tax Rate'] = tax_rate
        sop_source_terms['Tax Rate'] = "Calculated from taxation and revenue"
        sop_calculations['Tax Rate'] = f"({abs(taxation):,.2f} / {revenue:,.2f}) × 100 = {tax_rate:.2f}%"
        print(f"  ✅ Tax Rate: {tax_rate:.2f}%")
    
    # Effective Tax Rate = (Taxation / Profit Before Tax) × 100
    profit_before_tax = sop_metrics.get('Profit Before Tax', 0)
    if taxation != 0 and profit_before_tax != 0:
        eff_tax_rate = (abs(taxation) / profit_before_tax) * 100
        sop_metrics['Effective Tax Rate'] = eff_tax_rate
        sop_source_terms['Effective Tax Rate'] = "Calculated from taxation and profit before tax"
        sop_calculations['Effective Tax Rate'] = f"({abs(taxation):,.2f} / {profit_before_tax:,.2f}) × 100 = {eff_tax_rate:.2f}%"
        print(f"  ✅ Effective Tax Rate: {eff_tax_rate:.2f}%")
    
    print(f"\n📊 Fallback SOP extraction completed: {len(sop_metrics)} metrics")
    return sop_metrics, sop_source_terms, sop_calculations

def add_sop_metrics_to_excel(excel_file_path, company_type=None, extracted_text="", pdf_path=None):
    """Add SOP metrics sheet to existing Excel file using configurable SOP engine"""
    print(f"📊 Reading financial statements from: {excel_file_path}")
    
    # Read all sheets from the Excel file
    xl = pd.ExcelFile(excel_file_path)
    dataframes = []
    
    # Convert Excel sheets back to dataframes for processing
    for sheet_name in xl.sheet_names:
        df = pd.read_excel(excel_file_path, sheet_name=sheet_name)
        if not df.empty:
            dataframes.append(df)
            print(f"  📋 Loaded {sheet_name}: {len(df)} rows")
    
    if not dataframes:
        raise Exception("No data found in Excel file")
    
    # Initialize SOP Engine - auto-detect company type from PDF path
    if not company_type:
        # Try to auto-detect using PDF path
        company_type = detect_or_select_company_type(pdf_path)
    
    try:
        if company_type == "fallback":
            # Use fallback SOP extraction based on knowledge
            print(f"🔧 Using fallback SOP extraction (no company-specific config)")
            sop_metrics, sop_source_terms, sop_calculations = extract_fallback_sops(dataframes, extracted_text)
        else:
            # Check if this is a company-specific config file (like COMB.N.json)
            company_config_path = os.path.join("sop_configs", f"{company_type}.json")
            if os.path.exists(company_config_path):
                # Load company-specific config directly
                print(f"🎯 Loading company-specific config: {company_config_path}")
                sop_engine = SOPEngine(config_path=company_config_path)
                print(f"🔧 Using {company_type} company-specific SOP configuration")
            else:
                # Fallback to company type config (bank_config.json, etc.)
                sop_engine = SOPEngine(company_type=company_type)
                print(f"🔧 Using {company_type} SOP configuration")
            
            # Calculate SOP metrics using the engine (with text search capability)
            sop_metrics, sop_source_terms, sop_calculations = sop_engine.calculate_sop_metrics(dataframes, extracted_text)
    except FileNotFoundError:
        print(f"⚠️ No configuration found for '{company_type}'. Using fallback SOP extraction.")
        sop_metrics, sop_source_terms, sop_calculations = extract_fallback_sops(dataframes, extracted_text)
    
    print(f"📊 Calculated {len(sop_metrics)} SOP metrics using {company_type} configuration")
    
    # Add SOP metrics sheet to the existing Excel file
    print("💾 Adding SOP metrics sheet to Excel file...")
    
    # Read existing file to preserve other sheets
    with pd.ExcelWriter(excel_file_path, mode='a', engine='openpyxl', if_sheet_exists='replace') as writer:
        # Create SOP dataframe
        sop_data = []
        for metric in sop_metrics.keys():
            sop_data.append({
                "Metric": metric,
                "Value": f"{sop_metrics[metric]:,.2f}" if isinstance(sop_metrics[metric], (int, float)) else str(sop_metrics[metric]),
                "Source Term": sop_source_terms.get(metric, "Not tracked"),
                "Calculation Details": sop_calculations.get(metric, "Not tracked")
            })
        
        sop_df = pd.DataFrame(sop_data)
        sop_df.to_excel(writer, sheet_name="SOP_Metrics", index=False)
        
        # Apply formatting
        worksheet = writer.sheets["SOP_Metrics"]
        apply_excel_formatting(worksheet, sop_df)
    
    print(f"✅ SOP metrics sheet added with {len(sop_metrics)} metrics")

def detect_company_config_from_pdf(pdf_path):
    """Detect company-specific SOP configuration based on PDF filename"""
    
    # Extract base filename without extension
    base_filename = os.path.splitext(os.path.basename(pdf_path))[0]
    
    # Check if a company-specific JSON config exists
    company_config_path = os.path.join("sop_configs", f"{base_filename}.json")
    
    if os.path.exists(company_config_path):
        print(f"🎯 Found company-specific configuration: {company_config_path}")
        return base_filename, company_config_path
    else:
        print(f"📋 No company-specific config found for {base_filename}")
        print(f"🔍 Looking for: {company_config_path}")
        return None, None

def detect_or_select_company_type(pdf_path=None):
    """Detect or ask user to select company type for SOP configuration"""
    
    # First try to find company-specific config if PDF path is provided
    if pdf_path:
        company_id, config_path = detect_company_config_from_pdf(pdf_path)
        if company_id and config_path:
            return company_id
        else:
            # No company-specific config found, use fallback SOP extraction
            print("📋 No company-specific config found, will use fallback SOP extraction")
            return "fallback"
    
    # Fallback to listing available configurations
    sop_engine = SOPEngine()
    available_configs = sop_engine.list_available_configs()
    
    if not available_configs:
        print("⚠️ No SOP configurations found. Using fallback SOP extraction.")
        return "fallback"
    
    print("\n🏢 Available Company Types:")
    for i, config_type in enumerate(available_configs, 1):
        print(f"  {i}. {config_type.title()}")
    
    # For now, default to bank (later we can add interactive selection)
    print(f"\n🔧 Auto-selecting 'bank' configuration (default)")
    print("💡 To use a different configuration, modify the code or create custom configs")
    
    return "bank"

# =====================
# Step 5: Main Processing Function
# =====================
def process_annual_report(pdf_path, output_filename=None):
    """
    Process an annual report PDF and extract financial statements to Excel
    
    Args:
        pdf_path (str): Path to the PDF file
        output_filename (str): Optional custom output filename
    
    Returns:
        str: Path to the generated Excel file
    """
    if not os.path.exists(pdf_path):
        print(f"❌ Error: PDF file not found at {pdf_path}")
        return None
    
    print(f"🔄 Processing PDF: {pdf_path}")
    text = extract_pdf_text(pdf_path)
    
    if not text:
        print("❌ PDF text extraction failed.")
        return None
    
    print("✅ PDF text extracted successfully")
    print("🔄 Extracting financial statements...")
    
    tables = {
        "Profit or Loss": extract_profit_or_loss(text),
        "Comprehensive Income": extract_comprehensive_income(text),
        "Financial Position": extract_financial_position(text),
        "Changes in Equity": extract_changes_in_equity(text),
        "Cash Flows": extract_cash_flows(text)
    }
    
    # Generate output filename if not provided
    if not output_filename:
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_filename = f"{base_name}_Statements.xlsx"
    
    # STEP 1: Save the 5 financial statements first
    print("💾 Step 1: Saving financial statements to Excel...")
    excel_file = save_all_to_excel(tables, output_filename)
    print(f"✅ Financial statements saved: {excel_file}")
    
    # STEP 2: Add SOP metrics by reading from the saved Excel file
    print("🔄 Step 2: Adding SOP metrics...")
    try:
        # Auto-detect company type from PDF filename and use corresponding JSON config
        # Pass the PDF path for automatic configuration detection
        add_sop_metrics_to_excel(excel_file, company_type=None, extracted_text=text, pdf_path=pdf_path)
        print(f"✅ SOP metrics added to: {excel_file}")
    except Exception as e:
        print(f"❌ Error adding SOP metrics: {e}")
    
    print(f"🎉 Processing complete! Excel file created: {excel_file}")
    return excel_file

# =====================
# Step 6: Run Everything
# =====================
if __name__ == "__main__":
    # Update this path to your PDF file
    pdf_path = "Reports\HNBF.pdf"  # You can also use full path like r"D:\path\to\your\file.pdf"
    
    # Process the annual report
    result_file = process_annual_report(pdf_path)
    
    if result_file:
        print(f"\n✅ Success! Check your Excel file: {result_file}")
        print("📊 SOP Metrics have been added to the 'SOP_Metrics' sheet in the Excel file")
    else:
        print("\n❌ Processing failed. Please check the PDF path and try again.")
