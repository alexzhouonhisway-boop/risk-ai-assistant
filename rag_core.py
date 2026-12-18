import os, re, json, numpy as np
from getpass import getpass
from openai import OpenAI
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "1"
from sentence_transformers import SentenceTransformer

client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or getpass("DeepSeek Key："),
                base_url="https://api.deepseek.com")
emb_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")   # 已下载过，直接读本地
docs = json.load(open("docs.json", encoding="utf-8"))
emb = np.load("emb.npy")

def ask(question, system="你是一名银行信用风险分析师，用中文简洁回答。", model="deepseek-flash"):
    resp = client.chat.completions.create(model=model, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": question}])
    return resp.choices[0].message.content

def vsearch(question, k=4):
    q = emb_model.encode([question], normalize_embeddings=True)[0]
    return [docs[i] for i in np.argsort(-(emb @ q))[:k]]

def rag(question, k=4):
    context = "\n\n".join(f"《{d['doc']}》{d['text']}" for d in vsearch(question, k))
    system = ("你是银行监管合规助手。只能依据【参考条文】回答；"
              "如果条文列出了多种情形或条件，必须全部列出，不得遗漏；"
              "每个结论后用（《文件名》第X条）标出处；条文中没有的内容，"
              "直接回答“参考条文中未找到”，不要猜测。")
    return ask(f"【参考条文】\n{context}\n\n【问题】{question}", system=system)

print("就绪：", len(docs), "条")

# ===== 第二块：NL2SQL（中文查数据）=====
import duckdb
PQ = r"C:\Users\Administrator\credit-scoring-lc\data\ifrs9_input.parquet"
con = duckdb.connect()
con.sql(f"CREATE VIEW loans AS SELECT * FROM read_parquet('{PQ}')")
con.sql(r"""
CREATE OR REPLACE VIEW loans_clean AS
SELECT id, CAST(issue_month AS DATE) AS issue_month, default_flag,
       CAST(try_strptime(last_pymnt_d, '%b-%Y') AS DATE) AS last_pymnt_d,
       TRY_CAST(funded_amnt AS DOUBLE) AS funded_amnt,
       TRY_CAST(total_rec_prncp AS DOUBLE) AS total_rec_prncp,
       TRY_CAST(recoveries AS DOUBLE) AS recoveries,
       TRY_CAST(collection_recovery_fee AS DOUBLE) AS collection_recovery_fee,
       int_rate, score_band,
       DENSE_RANK() OVER (ORDER BY TRY_CAST(regexp_extract(score_band, '\(([^,]+),', 1) AS DOUBLE)) AS band_no
FROM loans
""")

SCHEMA = """表名：loans_clean（LendingClub 贷款，每行一笔，共 283,026 行；只包含 2015-01 至 2015-12 放款的贷款）
- id：贷款编号（文字）
- issue_month：放款月份（DATE，统一取当月1日）
- default_flag：是否违约（1=违约，0=未违约）
- last_pymnt_d：最后一次还款月份（DATE；有200笔从未还款，为空）
- funded_amnt：放款金额（美元）
- total_rec_prncp：已收回本金（美元）
- recoveries：核销后追回金额（美元）
- collection_recovery_fee：追收费用（美元）
- int_rate：年利率（百分数，如 13.99 表示 13.99%）
- score_band：评分卡分数区间（文字，如 '(-inf, 525.0]'）
- band_no：评分档编号 1–10，按分数区间从低到高
"""

def nl2sql(question):
    system = ("你是 DuckDB SQL 专家。根据下面的表结构，把用户的中文问题翻译成一条 DuckDB SQL。"
              "只输出 SQL 本身，不要解释；只能写 SELECT 查询，不得修改数据。"
              "如果问题超出表中数据的范围（例如问其他年份），"
              "输出：SELECT '超出数据范围：本表只含2015年放款' AS 提示\n" + SCHEMA)
    sql = ask(question, system=system).strip()
    return re.sub(r"^```(sql)?|```$", "", sql).strip()

def ask_data(question, sql=None, retry=1):
    if sql is None:
        sql = nl2sql(question)
    for i in range(retry + 1):
        if not re.match(r"(?is)^\s*(select|with)\b", sql):      # 安全闸门：每次都检查
            raise ValueError("拒绝执行非查询语句：" + sql)
        try:
            return sql, con.sql(sql).df()
        except Exception as e:
            if i == retry:                                       # 改过还错，就放弃
                raise
            print("SQL 报错，交回 AI 修改：", str(e)[:120])
            sql = nl2sql(f"{question}\n\n你上次写的 SQL：\n{sql}\n执行报错：{e}\n请改正，只输出新的 SQL。")

print("数据就绪：loans_clean", con.sql("SELECT COUNT(*) FROM loans_clean").fetchone()[0], "行")

def answer_data(question):
    sql, df = ask_data(question)
    PRIVATE = ["id"]                                   # 能指向具体客户的列
    safe = df.drop(columns=[c for c in PRIVATE if c in df.columns])
    table = safe.head(30).to_string(index=False)       # 只把去掉 id 后的表发给 AI
    system = ("你是银行风控分析师。只能依据【查询结果】回答，用中文写 2–4 句结论；"
              "数字照抄表里的，不要自己改小数位；表里没有的信息不要推测；"
              "最后一句说明口径：样本是 2015 年放款的 36 期贷款，"
              "为保护客户隐私，id 等能识别客户的列已在发给你之前删除，结论里说明'明细见下方表格'即可，不要说查询失败；"
              "违约率指这些贷款最终是否违约；再说明用了哪些字段、怎么算的。")
    ans = ask(f"【问题】{question}\n【SQL】{sql}\n【查询结果】\n{table}", system=system)
    return sql, df, ans

    # ===== 第三块：监控工具（PSI / AUC）=====
from sklearn.metrics import roc_auc_score

def band_dist(start, end):
    """某段放款月份里，各评分档的占比"""
    df = con.sql(f"""SELECT band_no, COUNT(*) AS n FROM loans_clean
        WHERE issue_month BETWEEN '{start}' AND '{end}'
        GROUP BY band_no ORDER BY band_no""").df()
    return df["n"].values / df["n"].sum()

def psi(base, cur):
    base, cur = np.clip(base, 1e-6, None), np.clip(cur, 1e-6, None)
    return np.sum((cur - base) * np.log(cur / base))

def auc_period(start, end):
    """某段放款月份里，评分档区分违约的能力"""
    df = con.sql(f"""SELECT default_flag, band_no FROM loans_clean
        WHERE issue_month BETWEEN '{start}' AND '{end}'""").df()
    return roc_auc_score(df["default_flag"], -df["band_no"])

    
TOOLS = [
 {"type": "function", "function": {
   "name": "calc_psi",
   "description": "计算两段放款月份之间评分档分布的 PSI（客群稳定性）。日期格式 YYYY-MM-01，数据只有 2015 年",
   "parameters": {"type": "object", "properties": {
       "base_start": {"type": "string"}, "base_end": {"type": "string"},
       "cur_start": {"type": "string"}, "cur_end": {"type": "string"}},
     "required": ["base_start", "base_end", "cur_start", "cur_end"]}}},
 {"type": "function", "function": {
   "name": "calc_auc",
   "description": "计算某段放款月份评分卡的 AUC（区分好坏客户的能力）。日期格式 YYYY-MM-01",
   "parameters": {"type": "object", "properties": {
       "start": {"type": "string"}, "end": {"type": "string"}},
     "required": ["start", "end"]}}},
]

FUNCS = {   # 工具名 → 真正执行的 Python 函数
 "calc_psi": lambda base_start, base_end, cur_start, cur_end:
     round(float(psi(band_dist(base_start, base_end), band_dist(cur_start, cur_end))), 4),
 "calc_auc": lambda start, end: round(float(auc_period(start, end)), 4),
}

def agent(question, model="deepseek-flash"):
    SYSTEM_MON = ("你是模型监控分析师。需要数字时必须调用工具，不能自己编。"
    "判断只用以下规则：PSI < 0.1 稳定，0.1–0.25 需关注，> 0.25 显著漂移（业内惯例）；"
    "AUC 比基准下降超过 0.02 需关注（本项目设定）。规则里没有的阈值不要自己编。"
    "报告结构：一句话结论 → 指标表 → 解读 → 局限。局限要写：样本是 2015 年放款的 36 期贷款，"
    "违约指最终是否违约；AUC 按 10 个评分档计算，比原始分数略粗。"    
    "数据背景：样本只保留已结清和已核销的贷款，每笔结局已确定，标签不会再变；"
    "但放款越晚，未结清而被剔除的贷款越多，存在选择偏差。不要写数据背景以外的局限。")
                
    msgs = [{"role": "system", "content": SYSTEM_MON},
            {"role": "user", "content": question}]
    for _ in range(5):                                  # 最多来回 5 轮，防止死循环
        m = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS).choices[0].message
        if not m.tool_calls:
            return m.content
        msgs.append(m)
        for tc in m.tool_calls:
            args = json.loads(tc.function.arguments)
            result = FUNCS[tc.function.name](**args)    # 在本机执行工具
            print("调用工具：", tc.function.name, args, "→", result)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
    return "超过 5 轮仍未完成"

    
def monitor_report(question, path="监控报告.md"):
    report = agent(question)
    with open(path, "w", encoding="utf-8") as f:   # encoding 防止中文乱码
        f.write(report)
    print("已保存：", path)
    return report
