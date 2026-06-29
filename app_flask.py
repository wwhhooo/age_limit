"""
app_flask.py — веб-интерфейс на Flask.

Запуск:
    python app_flask.py
Затем открой в браузере http://127.0.0.1:5000
"""

from flask import Flask, request, render_template_string
from predict import predict, load_model

app = Flask(__name__)


def color_for(label: str) -> str:
    """Цвет категории: зелёный/янтарный/красный по возрастанию возраста."""
    if label.startswith("0+"):
        return "#16a34a"
    if label.startswith("12+"):
        return "#d97706"
    return "#dc2626"  # 18+


PAGE = """
<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Возрастной рейтинг фильма</title>
<style>
  :root{
    --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
    --bg:#f1f5f9; --card:#ffffff; --accent:#4f46e5; --accent-press:#4338ca;
  }
  *{box-sizing:border-box}
  body{
    margin:0; background:var(--bg); color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    line-height:1.5; padding:32px 16px;
  }
  .card{
    max-width:680px; margin:0 auto; background:var(--card);
    border:1px solid var(--line); border-radius:18px; overflow:hidden;
    box-shadow:0 12px 40px -12px rgba(15,23,42,.18);
  }
  .head{
    background:var(--ink); color:#fff; padding:22px 28px;
    display:flex; align-items:center; gap:14px;
  }
  .head svg{flex:none}
  .head h1{font-size:19px; margin:0; font-weight:650; letter-spacing:.2px}
  .head p{margin:2px 0 0; font-size:13px; color:#94a3b8}
  .body{padding:28px}
  label.fld{display:block; font-size:13px; font-weight:600; color:var(--muted);
    margin-bottom:8px; text-transform:uppercase; letter-spacing:.4px}
  textarea{
    width:100%; min-height:150px; resize:vertical; padding:14px 16px;
    font-size:15px; font-family:inherit; color:var(--ink);
    border:1px solid var(--line); border-radius:12px; background:#fcfdff;
  }
  textarea:focus{outline:none; border-color:var(--accent);
    box-shadow:0 0 0 3px rgba(79,70,229,.15)}
  .btn{
    margin-top:16px; width:100%; padding:13px 18px; font-size:15px; font-weight:600;
    color:#fff; background:var(--accent); border:0; border-radius:12px; cursor:pointer;
    transition:background .15s;
  }
  .btn:hover{background:var(--accent-press)}
  .btn:focus-visible{outline:3px solid rgba(79,70,229,.4); outline-offset:2px}
  .result{margin-top:26px; padding-top:24px; border-top:1px solid var(--line)}
  .verdict{font-size:13px; color:var(--muted); margin-bottom:10px}
  .pill{
    display:inline-block; padding:8px 16px; border-radius:999px;
    font-size:17px; font-weight:700; color:#fff;
  }
  .bars{margin-top:22px; display:flex; flex-direction:column; gap:12px}
  .bar-row{display:grid; grid-template-columns:190px 1fr 46px; align-items:center; gap:12px}
  .bar-name{font-size:14px; color:var(--ink)}
  .track{height:12px; background:#eef2f7; border-radius:999px; overflow:hidden}
  .fill{height:100%; border-radius:999px}
  .bar-val{font-size:13px; color:var(--muted); text-align:right; font-variant-numeric:tabular-nums}
  .foot{padding:16px 28px; border-top:1px solid var(--line);
    font-size:12px; color:var(--muted); display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap}
  @media (max-width:520px){.bar-row{grid-template-columns:120px 1fr 42px}}
  @media (prefers-reduced-motion:no-preference){.fill{transition:width .5s ease}}
</style>
</head>
<body>
<main class="card">
  <header class="head">
    <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8"
         stroke-linecap="round" stroke-linejoin="round">
      <rect x="2.5" y="6.5" width="19" height="13" rx="2"/>
      <path d="M2.5 10.5h19M7 6.5 9 3M12 6.5 14 3M17 6.5 19 3"/>
    </svg>
    <div>
      <h1>Возрастной рейтинг фильма</h1>
      <p>Определяет категорию по описанию · модель: {{ model_name }}</p>
    </div>
  </header>

  <div class="body">
    <form method="post">
      <label class="fld" for="text">Описание фильма (на английском)</label>
      <textarea id="text" name="text"
        placeholder="A retired detective is pulled back into a violent case...">{{ text or '' }}</textarea>
      <button class="btn" type="submit">Определить рейтинг</button>
    </form>

    {% if result %}
    <section class="result">
      <div class="verdict">Скорее всего:</div>
      <span class="pill" style="background:{{ result.color }}">{{ result.label }}</span>

      {% if result.bars %}
      <div class="bars">
        {% for b in result.bars %}
        <div class="bar-row">
          <div class="bar-name">{{ b.name }}</div>
          <div class="track"><div class="fill" style="width:{{ b.pct }}%; background:{{ b.color }}"></div></div>
          <div class="bar-val">{{ b.pct }}%</div>
        </div>
        {% endfor %}
      </div>
      {% endif %}
    </section>
    {% endif %}
  </div>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    text = None
    result = None
    if request.method == "POST":
        text = request.form.get("text", "")
        if text.strip():
            r = predict(text)
            bars = []
            if r["proba"]:
                for name, p in r["proba"].items():
                    bars.append({"name": name, "pct": round(p * 100),
                                 "color": color_for(name)})
            result = {"label": r["label"], "color": color_for(r["label"]), "bars": bars}
    model_name = load_model()["model_name"]
    return render_template_string(PAGE, text=text, result=result, model_name=model_name)


if __name__ == "__main__":
    load_model()
    app.run(debug=True, port=5000)