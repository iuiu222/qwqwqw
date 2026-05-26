import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

def init_session_state():
    if 'search_history' not in st.session_state:
        st.session_state.search_history = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []

def search(query):
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/search",
            json={"query": query, "k": 3}
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"搜索失败: {str(e)}")
        return None

def semantic_search(query, k=3):
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/semantic_search",
            json={"query": query, "k": k}
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"语义搜索失败: {str(e)}")
        return None

def upload_file(file):
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post(f"{API_BASE_URL}/api/upload", files=files)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"文件上传失败: {str(e)}")
        return None

def list_files():
    try:
        response = requests.get(f"{API_BASE_URL}/api/files")
        response.raise_for_status()
        return response.json().get("files", [])
    except Exception as e:
        st.error(f"获取文件列表失败: {str(e)}")
        return []

def delete_file(filename):
    try:
        response = requests.delete(f"{API_BASE_URL}/api/files/{filename}")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"删除文件失败: {str(e)}")
        return None

def reindex():
    try:
        response = requests.post(f"{API_BASE_URL}/api/reindex")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"重新索引失败: {str(e)}")
        return None

def main():
    init_session_state()
    
    st.set_page_config(
        page_title="智能语义搜索引擎",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 智能语义搜索引擎")
    st.markdown("基于LangChain实现的智能搜索系统，支持语义检索增强")
    
    tab1, tab2, tab3 = st.tabs(["问答搜索", "语义检索", "文件管理"])
    
    with tab1:
        st.subheader("智能问答搜索")
        query = st.text_input("输入您的问题:", placeholder="请输入要搜索的内容...")
        
        col1, col2 = st.columns([1, 4])
        with col1:
            search_button = st.button("搜索")
        with col2:
            st.write("")
        
        if search_button and query:
            with st.spinner("正在搜索..."):
                result = search(query)
                if result:
                    st.session_state.search_history.append(query)
                    st.success("搜索完成!")
                    
                    st.subheader("答案")
                    st.write(result["answer"])
                    
                    if result["sources"]:
                        st.subheader("参考来源")
                        for i, source in enumerate(result["sources"], 1):
                            with st.expander(f"来源 {i}: {source['source']}"):
                                st.write(source["content"])
    
    with tab2:
        st.subheader("语义检索")
        query = st.text_input("输入检索关键词:", placeholder="请输入检索关键词...", key="semantic_query")
        k = st.slider("返回结果数量:", min_value=1, max_value=10, value=3)
        
        if st.button("检索") and query:
            with st.spinner("正在语义检索..."):
                result = semantic_search(query, k)
                if result:
                    st.success(f"找到 {len(result['results'])} 个相关结果")
                    for i, item in enumerate(result["results"], 1):
                        with st.expander(f"结果 {i}: {item['source']}"):
                            st.write(item["content"])
    
    with tab3:
        st.subheader("文件管理")
        
        uploaded_file = st.file_uploader("上传文档", type=["txt", "pdf", "docx"])
        if uploaded_file is not None:
            with st.spinner("正在上传并索引..."):
                result = upload_file(uploaded_file)
                if result:
                    st.success(result["message"])
        
        st.subheader("已上传的文件")
        files = list_files()
        if files:
            for file in files:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"{file['name']} ({file['size']} bytes)")
                with col2:
                    if st.button("删除", key=f"delete_{file['name']}"):
                        delete_file(file["name"])
                        st.rerun()
        else:
            st.info("暂无上传的文件")
        
        if st.button("重新索引所有文件"):
            with st.spinner("正在重新索引..."):
                result = reindex()
                if result:
                    st.success(result["message"])
    
    if st.session_state.search_history:
        st.sidebar.subheader("搜索历史")
        for i, history in enumerate(reversed(st.session_state.search_history[-10:]), 1):
            if st.sidebar.button(history, key=f"history_{i}"):
                with st.spinner("正在搜索..."):
                    result = search(history)
                    if result:
                        st.subheader("答案")
                        st.write(result["answer"])
                        
                        if result["sources"]:
                            st.subheader("参考来源")
                            for j, source in enumerate(result["sources"], 1):
                                with st.expander(f"来源 {j}: {source['source']}"):
                                    st.write(source["content"])

if __name__ == "__main__":
    main()
