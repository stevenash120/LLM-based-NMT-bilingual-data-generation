import streamlit as st
import pandas as pd
import google.generativeai as genai
from openai import OpenAI
import time
import json
import io
import traceback

# --- 页面基础配置 ---
st.set_page_config(
    page_title="NMT 医药语料增强工具",
    page_icon="💊",
    layout="wide"
)

# --- 默认 Prompt 模板 (基于您的专业需求定制) ---
DEFAULT_PROMPT = """你是一个专业的医药领域翻译与语料生成专家。

背景/语境: "{context}"
核心术语(原文): "{src}"
核心术语(参考译文): "{tgt}"

任务指令：
利用上述中英文术语或相关要求进行造句，术语或相关要求需要完整包含在句子中。
每组术语一共需要造 30 个句子。

具体要求：
1. 【领域限定】句子内容需要与医疗器械、临床、非临床或药学相关。
2. 【质量标准】句子中英文要对应、地道、准确、专业、流畅。例句不需要太长。
3. 【语法禁忌】
   - 禁止使用悬垂结构（即逻辑主语错误）的英文。
   - 禁止使用 there be 句式。
4. 【固定术语映射】
   - 医生 ↔ physician
   - 研究人员 ↔ investigator
   - 研究 ↔ study
   - 方案 ↔ protocol
   - (以及参考核心术语中的定义)

输出格式：
请务必返回纯 JSON 列表格式（不要返回Markdown表格，以便系统提取），格式如下：
[
    {"src": "English sentence containing the term...", "tgt": "包含术语的中文对应句..."},
    {"src": "...", "tgt": "..."}
]
"""

# --- 默认术语表 ---
DEFAULT_GLOSSARY = """医生 : physician
研究人员 : investigator
研究 : study
方案 : protocol"""

# --- 侧边栏配置 ---
with st.sidebar:
    st.header("⚙️ 设置面板")
    
    # 1. API 配置
    with st.expander("🔌 API 连接设置", expanded=True):
        provider = st.radio(
            "选择 API 提供商",
            ("Google Gemini (免费版)", "OpenAI 兼容 (SiliconFlow/DeepSeek)"),
            index=1
        )
        
        api_key = ""
        base_url = ""
        model_name = ""
        
        if provider == "Google Gemini (免费版)":
            api_key = st.text_input("Google API Key", type="password")
            model_options = ["gemini-2.0-flash-exp", "gemini-1.5-pro"]
            input_mode = st.toggle("手动输入模型 ID", value=False)
            model_name = st.text_input("模型 ID", value="gemini-2.0-flash-exp") if input_mode else st.selectbox("选择模型", model_options)
                
        else: # OpenAI 兼容模式
            base_url = st.text_input("Base URL", value="https://api.siliconflow.cn/v1")
            api_key = st.text_input("API Key", type="password")
            model_name = st.text_input("模型 ID", value="deepseek-ai/DeepSeek-V3")

    st.markdown("---")
    
    # 2. 筛选关键词
    filter_keyword = st.text_input(
        "筛选关键词 (K列)",
        value="Yana",
        help="系统将只处理 K 列包含此关键词的行"
    )

    st.markdown("---")

    # 3. 提示词与术语表配置 (已更新默认值)
    with st.expander("📝 Prompt 与 术语表", expanded=True):
        st.markdown("**1. 强制术语表 (Glossary)**")
        st.caption("预设了您要求的特定映射。")
        glossary_input = st.text_area(
            "术语表输入",
            value=DEFAULT_GLOSSARY,
            height=120
        )

        st.markdown("**2. Prompt 模板**")
        st.caption("已包含：临床/器械背景、无悬垂结构、无There be等要求。")
        user_prompt_template = st.text_area(
            "编辑模板",
            value=DEFAULT_PROMPT,
            height=400
        )

# --- 核心处理函数 ---

def get_gemini_response(prompt, model_name, api_key):
    """调用 Google Gemini API"""
    try:
        genai.configure(api_key=api_key)
        generation_config = {"temperature": 0.7, "response_mime_type": "application/json"}
        model = genai.GenerativeModel(model_name=model_name, generation_config=generation_config)
        response = model.generate_content(prompt)
        return json.loads(response.text)
    except Exception as e:
        return {"error": str(e)}

def get_openai_response(prompt, model_name, api_key, base_url):
    """调用 OpenAI 兼容 API"""
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        messages = [
            {"role": "system", "content": "You are a helpful assistant. You must verify that your output is a valid JSON list."},
            {"role": "user", "content": prompt}
        ]
        try:
            response = client.chat.completions.create(
                model=model_name, messages=messages, response_format={"type": "json_object"}, temperature=0.7
            )
        except:
            response = client.chat.completions.create(
                model=model_name, messages=messages, temperature=0.7
            )

        content = response.choices[0].message.content
        if content.startswith("```"):
            content = content.replace("```json", "").replace("```", "")
        return json.loads(content)
    except Exception as e:
        return {"error": str(e)}

def process_excel(df, api_key, keyword, model_version, provider, base_url, prompt_template, glossary_text):
    """主处理逻辑"""
    generated_data = []
    skipped_logs = []
    
    IDX_CONTEXT, IDX_SRC, IDX_TGT, IDX_FILTER = 0, 3, 5, 10
    
    if df.shape[1] <= IDX_FILTER:
        st.error(f"列数不足 (需至少11列)")
        return None, None

    df_filtered = df[df.iloc[:, IDX_FILTER].astype(str).str.contains(keyword, case=False, na=False)]
    total_rows = len(df_filtered)
    
    if total_rows == 0:
        st.warning(f"未找到包含 '{keyword}' 的数据")
        return None, None

    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # 处理术语表字符串
    glossary_section = ""
    if glossary_text.strip():
        glossary_section = f"\n\n【全局强制术语表 (Glossary)】\n请在生成过程中，如果遇到以下词汇，严格遵循此翻译：\n{glossary_text}\n"

    for i, (index, row) in enumerate(df_filtered.iterrows()):
        progress_bar.progress((i + 1) / total_rows)
        status_text.text(f"处理中: {i + 1}/{total_rows} (行 {index + 1})")
        
        val_context = row.iloc[IDX_CONTEXT]
        val_src = row.iloc[IDX_SRC]
        val_tgt = row.iloc[IDX_TGT]
        
        if pd.isna(val_context) or pd.isna(val_src) or pd.isna(val_tgt):
            skipped_logs.append(f"Row {index + 1}: 跳过 (空值)")
            continue
            
        # --- Prompt 构建 ---
        # 1. 替换模板中的变量
        final_prompt = prompt_template.format(
            context=val_context,
            src=val_src,
            tgt=val_tgt
        )
        # 2. 注入全局术语表
        final_prompt += glossary_section
        
        # API 调用
        if "Google" in provider:
            result_json = get_gemini_response(final_prompt, model_version, api_key)
            time.sleep(2)
        else:
            result_json = get_openai_response(final_prompt, model_version, api_key, base_url)
            time.sleep(0.5)
        
        # 结果解析
        items = []
        if isinstance(result_json, list): items = result_json
        elif isinstance(result_json, dict):
            for k in ["sentences", "data", "examples"]:
                if k in result_json and isinstance(result_json[k], list):
                    items = result_json[k]; break
            if not items and "error" in result_json:
                skipped_logs.append(f"Row {index + 1}: API Error - {result_json['error']}")
                continue
        
        if items:
            origin_info = f"Row {index + 1}: [问题] {str(val_context)[:20]}... | [原文] {val_src}"
            for idx, item in enumerate(items):
                generated_data.append({
                    "Origin Info": origin_info if idx == 0 else "",
                    "Source": item.get("src", ""),
                    "Target": item.get("tgt", "")
                })
        else:
            if "error" not in str(result_json):
                 skipped_logs.append(f"Row {index + 1}: 格式解析失败")

    status_text.text("完成！")
    return generated_data, skipped_logs

def to_excel(data_list):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        pd.DataFrame(data_list).to_excel(writer, index=False)
    return output.getvalue()

# --- UI 主体 ---

st.title("💊 NMT 医药语料增强工具")
st.caption("支持自定义 Prompt 模板与强制术语表 (Glossary)")

if "processed_data" not in st.session_state: st.session_state.processed_data = None
if "skipped_logs" not in st.session_state: st.session_state.skipped_logs = [] 

uploaded_file = st.file_uploader("📂 上传 Excel", type=["xlsx"])

if uploaded_file:
    try:
        df = pd.read_excel(uploaded_file)
        if st.button("🚀 开始生成", type="primary"):
            if not api_key: st.error("请填写 API Key"); st.stop()
            
            with st.spinner("AI 正在工作中..."):
                st.session_state.processed_data = None
                st.session_state.skipped_logs = []
                
                results, logs = process_excel(
                    df, api_key, filter_keyword, model_name, provider, base_url,
                    user_prompt_template, glossary_input
                )
                
                if logs: st.session_state.skipped_logs = logs
                if results: 
                    st.session_state.processed_data = results
                    st.success(f"生成完成! ({len(results)} 条)")
                else: st.error("未生成数据")

    except Exception as e:
        st.error(f"Error: {e}")

if st.session_state.processed_data:
    st.download_button("💾 下载 Excel", to_excel(st.session_state.processed_data), "corpus.xlsx")
    st.dataframe(pd.DataFrame(st.session_state.processed_data).head(50))

if st.session_state.skipped_logs:
    with st.expander("⚠️ 日志", expanded=True):
        for log in st.session_state.skipped_logs: st.warning(log)