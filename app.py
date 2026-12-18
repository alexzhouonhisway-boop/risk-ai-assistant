import streamlit as st
from rag_core import rag, vsearch, answer_data, monitor_report

st.set_page_config(page_title="风控智能助手", page_icon="🏦", layout="wide")
st.title("风控智能助手")
st.caption("监管问答 · 中文查数据 · 模型监控报告（演示版，只用公开数据）")

tab1, tab2, tab3 = st.tabs(["📜 监管问答", "📊 中文查数据", "📈 模型监控报告"])

with tab1:
    q = st.text_input("问一个监管问题", placeholder="例如：贷款逾期多少天应至少归为次级类？", key="q1")
    if st.button("提问", key="b1") and q:
        with st.spinner("正在检索条文并生成回答……"):
            ans = rag(q)
        st.markdown(ans)
        with st.expander("查看检索到的原文条文"):
            for d in vsearch(q):
                st.markdown(f"**《{d['doc']}》** {d['text']}")

with tab2:
    q2 = st.text_input("用中文问数据", placeholder="例如：每个评分档的违约率是多少？", key="q2")
    if st.button("查询", key="b2") and q2:
        with st.spinner("AI 写 SQL → 本机查询 → 生成结论……"):
            try:
                sql, df, ans = answer_data(q2)
            except Exception as e:
                st.error(f"查询失败：{e}")
                st.stop()
        st.markdown(ans)
        st.dataframe(df)
        with st.expander("查看 AI 写的 SQL"):
            st.code(sql, language="sql")

with tab3:
    q3 = st.text_area("监控要求", key="q3",
        value="以 2015 年第一季度为基准，分别看第二、三、四季度的 PSI 和 AUC，写一份季度监控报告。")
    if st.button("生成报告", key="b3"):
        with st.spinner("AI 正在调用 PSI / AUC 工具……"):
            report = monitor_report(q3)
        st.markdown(report)
        st.download_button("下载报告（.md）", report, file_name="监控报告.md")