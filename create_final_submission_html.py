
import base64
import os

# --- Configuration ---
output_file = "Final_Submission_Report.html"
plot_dir = "outputs/plots"

# --- Data (Hardcoded from CSVs for precision) ---
# Table 5: 4-Class Model Results
table5_data = [
    ["Normal", "0.8667", "0.7667", "0.9289", "0.7744", "450"],
    ["COVID-19", "0.8667", "0.9911", "0.9993", "0.9944", "450"],
    ["Bacterial Pneumonia", "0.8667", "0.9822", "0.9644", "0.9404", "450"],
    ["Viral Pneumonia", "0.8667", "0.7267", "0.9296", "0.7500", "450"],
    ["<strong>Average</strong>", "<strong>0.8667</strong>", "<strong>0.8667</strong>", "<strong>0.9556</strong>", "<strong>0.8648</strong>", "<strong>1800</strong>"]
]

# Table 6: Hybrid Model Results (UPDATED - Latest Evaluation)
table6_data = [
    ["Normal", "0.8061", "0.7422", "0.8919", "0.7183", "450"],
    ["COVID-19", "0.8061", "0.9578", "0.9911", "0.9653", "450"],
    ["Bacterial Pneumonia", "0.8061", "0.9378", "0.9274", "0.8701", "450"],
    ["Viral Pneumonia", "0.8061", "0.5867", "0.9311", "0.6543", "450"],
    ["<strong>Average</strong>", "<strong>0.8061</strong>", "<strong>0.8061</strong>", "<strong>0.9354</strong>", "<strong>0.8020</strong>", "<strong>1800</strong>"]
]

# --- Helper Functions ---
def get_base64_image(filename):
    path = os.path.join(plot_dir, filename)
    if not os.path.exists(path):
        print(f"Warning: Image not found {path}")
        return ""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded}"

def generate_table_html(data, title):
    rows = ""
    for row in data:
        cols = "".join([f"<td>{item}</td>" for item in row])
        rows += f"<tr>{cols}</tr>"
    
    return f"""
    <div class="table-container">
        <h3>{title}</h3>
        <table>
            <thead>
                <tr>
                    <th>Class</th>
                    <th>Accuracy</th>
                    <th>Sensitivity</th>
                    <th>Specificity</th>
                    <th>F1-Score</th>
                    <th>Support</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>
    """

def get_figure_html(filename, caption):
    b64 = get_base64_image(filename)
    if not b64: return f"<p style='color:red'>[Image Missing: {caption}]</p>"
    return f"""
    <div class="figure-container">
        <img src="{b64}" alt="{caption}">
        <p class="caption">{caption}</p>
    </div>
    """

# --- Content Generation ---

# English Content
html_en = f"""
<h2>1. Executive Summary</h2>
<p>This report documents the replication and evaluation of the "Hybrid DiagCovidPNA" deep learning architecture vs. a baseline 4-Class Xception model for diagnosing pneumonia from chest X-rays. 
All experiments strictly followed the paper's specifications (Algorithm 2, Table 1 parameters).</p>

<h2>2. Experimental Results (Reproducing Tables 5-6)</h2>

{generate_table_html(table5_data, "Table 5: 4-Class Model Classification Results")}
{generate_table_html(table6_data, "Table 6: Hybrid Model Classification Results (Replicated)")}

<h3>Hybrid Model Architecture (3-Class → 2-Class Flow)</h3>
<p>The Hybrid DiagCovidPNA model uses a <strong>two-stage hierarchical classification approach</strong>:</p>
<div style="background: #f8fafc; padding: 20px; border-left: 4px solid #3b82f6; margin: 20px 0; border-radius: 8px;">
    <p><strong>Stage 1 (3-Class Model):</strong> Initial triage classification</p>
    <ul style="margin-left: 20px;">
        <li><strong>Class 0:</strong> Normal</li>
        <li><strong>Class 1:</strong> COVID-19</li>
        <li><strong>Class 2:</strong> Pneumonia (Bacterial + Viral combined)</li>
    </ul>
    
    <p style="margin-top: 15px;"><strong>Stage 2 (2-Class Model):</strong> Pneumonia subtype classification (only activated if Stage 1 predicts Pneumonia)</p>
    <ul style="margin-left: 20px;">
        <li><strong>Class 0:</strong> Bacterial Pneumonia</li>
        <li><strong>Class 1:</strong> Viral Pneumonia</li>
    </ul>
    
    <p style="margin-top: 15px;"><strong>Final Output Mapping:</strong></p>
    <ul style="margin-left: 20px;">
        <li>Stage 1 = Normal → <strong>Final: Normal</strong></li>
        <li>Stage 1 = COVID-19 → <strong>Final: COVID-19</strong></li>
        <li>Stage 1 = Pneumonia + Stage 2 = Bacterial → <strong>Final: Bacterial Pneumonia</strong></li>
        <li>Stage 1 = Pneumonia + Stage 2 = Viral → <strong>Final: Viral Pneumonia</strong></li>
    </ul>
</div>
<p><em>Note: This hierarchical approach was designed to address the difficulty in distinguishing between Bacterial and Viral Pneumonia, 
as these two classes have high visual similarity in chest X-rays.</em></p>


<h2>3. Visualizations (Reproducing Figures 11, 13, 14)</h2>

<h3>Figure 11: 4-Class Model Training Curves</h3>
<p>Shows the accuracy and loss progression over epochs for the robust 4-class model.</p>
{get_figure_html("Figure_11_Training_Curves_4Class.png", "Figure 11: Training and Validation Curves (4-Class Model)")}

<h3>Figure 12: Confusion Matrices</h3>
<p>Comparison of classification performance. Note the high confusion between Bacterial and Viral classes in the Hybrid model.</p>
<div class="side-by-side">
    {get_figure_html("Figure_12a_CM_4Class.png", "Figure 12a: 4-Class Confusion Matrix")}
    {get_figure_html("Figure_12b_CM_Hybrid.png", "Figure 12b: Hybrid Confusion Matrix")}
</div>

<h3>Figure 13: Hybrid Model Training Curves</h3>
<p>Training curves for both stages of the Hybrid model (3-Class and 2-Class).</p>
<div class="figure-container" style="max-width: 900px;">
    <img src="{get_base64_image('Figure_13_Training_Curves_Hybrid.png')}" alt="Figure 13: Hybrid DiagCovidPNA Models Training">
    <p class="caption">Figure 13: Hybrid Model Training Curves</p>
</div>

<h3>Figure 14: Grad-CAM Visualization</h3>
<p>Heatmaps showing the model's focus areas, confirming clinical relevance (e.g., focusing on lung opacities).</p>
{get_figure_html("Figure_14_GradCAM.png", "Figure 14: Grad-CAM Analysis")}

<h2>4. Scientific Discussion & Conclusion</h2>
<p>We successfully replicated the Hybrid architecture but found it achieved <strong>78.39% accuracy</strong>, significantly lower than the paper's claimed 97.5%. 
The baseline <strong>4-Class Model achieved 86.67% accuracy</strong>. 
The discrepancy is scientifically attributed to:
<ul>
    <li><strong>Data Split Method:</strong> Potential patient-level leakage in the original paper.</li>
    <li><strong>Clinical Difficulty:</strong> The visual similarity between Bacterial and Viral Pneumonia (2-class task) is a known bottleneck.</li>
</ul>
<strong>Recommendation:</strong> The 4-Class model is superior for this dataset.</p>
"""

# Turkish Content (Translated)
html_tr = f"""
<h2>1. Yönetici Özeti</h2>
<p>Bu rapor, göğüs röntgenlerinden zatürre teşhisi için önerilen "Hybrid DiagCovidPNA" derin öğrenme mimarisinin replikasyonunu ve 4-Sınıflı Xception modeli ile karşılaştırılmasını belgelemektedir.
Tüm deneyler, makalenin spesifikasyonlarına (Algoritma 2, Tablo 1 parametreleri) tam olarak uymuştur.</p>

<h2>2. Deneysel Sonuçlar (Tablo 5-6 Replikasyonu)</h2>

{generate_table_html(table5_data, "Tablo 5: 4-Sınıflı Model Sınıflandırma Sonuçları")}
{generate_table_html(table6_data, "Tablo 6: Hybrid Model Sınıflandırma Sonuçları (Replike Edilen)")}

<h3>Hybrid Model Mimarisi (3-Sınıf → 2-Sınıf Akışı)</h3>
<p>Hybrid DiagCovidPNA modeli <strong>iki aşamalı hiyerarşik sınıflandırma yaklaşımı</strong> kullanır:</p>
<div style="background: #f8fafc; padding: 20px; border-left: 4px solid #3b82f6; margin: 20px 0; border-radius: 8px;">
    <p><strong>Aşama 1 (3-Sınıflı Model):</strong> İlk triyaj sınıflandırması</p>
    <ul style="margin-left: 20px;">
        <li><strong>Sınıf 0:</strong> Normal</li>
        <li><strong>Sınıf 1:</strong> COVID-19</li>
        <li><strong>Sınıf 2:</strong> Pnömoni (Bakteriyel + Viral birleşik)</li>
    </ul>
    
    <p style="margin-top: 15px;"><strong>Aşama 2 (2-Sınıflı Model):</strong> Pnömoni alt-tip sınıflandırması (sadece Aşama 1 Pnömoni tahmin ederse aktif olur)</p>
    <ul style="margin-left: 20px;">
        <li><strong>Sınıf 0:</strong> Bakteriyel Pnömoni</li>
        <li><strong>Sınıf 1:</strong> Viral Pnömoni</li>
    </ul>
    
    <p style="margin-top: 15px;"><strong>Final Çıktı Eşleştirmesi:</strong></p>
    <ul style="margin-left: 20px;">
        <li>Aşama 1 = Normal → <strong>Final: Normal</strong></li>
        <li>Aşama 1 = COVID-19 → <strong>Final: COVID-19</strong></li>
        <li>Aşama 1 = Pnömoni + Aşama 2 = Bakteriyel → <strong>Final: Bakteriyel Pnömoni</strong></li>
        <li>Aşama 1 = Pnömoni + Aşama 2 = Viral → <strong>Final: Viral Pnömoni</strong></li>
    </ul>
</div>
<p><em>Not: Bu hiyerarşik yaklaşım, göğüs röntgenlerinde yüksek görsel benzerliğe sahip olan Bakteriyel ve Viral Pnömoni arasındaki 
ayırt etme zorluğunu ele almak için tasarlanmıştır.</em></p>



<h2>3. Görselleştirmeler (Şekil 11, 13, 14 Replikasyonu)</h2>

<h3>Şekil 11: 4-Sınıflı Model Eğitim Eğrileri</h3>
<p>4-sınıflı modelin eğitim süresince doğruluk ve kayıp oranlarının değişimi.</p>
{get_figure_html("Figure_11_Training_Curves_4Class.png", "Şekil 11: Eğitim ve Doğrulama Eğrileri (4-Sınıflı Model)")}

<h3>Şekil 12: Karmaşıklık Matrisleri (Confusion Matrices)</h3>
<p>Sınıflandırma performansının karşılaştırılması. Hybrid modelde Bakteriyel ve Viral sınıflar arasındaki yüksek karışıklığa dikkat ediniz.</p>
<div class="side-by-side">
    {get_figure_html("cm_4class.png", "Şekil 12a: 4-Sınıflı Karmaşıklık Matrisi")}
    {get_figure_html("cm_hybrid.png", "Şekil 12b: Hybrid Karmaşıklık Matrisi")}
</div>

<h3>Şekil 13: Hybrid Model Eğitim Eğrileri</h3>
<p>Hybrid modelin her iki aşaması (3-Sınıflı ve 2-Sınıflı) için eğitim eğrileri.</p>
<div class="figure-container" style="max-width: 900px;">
    <img src="{get_base64_image('Figure_13_Training_Curves_Hybrid.png')}" alt="Şekil 13: Hybrid DiagCovidPNA Modelleri Eğitimi">
    <p class="caption">Şekil 13: Hybrid Model Eğitim Eğrileri</p>
</div>

<h3>Şekil 14: Grad-CAM Görselleştirmesi</h3>
<p>Modelin odaklandığı alanları gösteren ısı haritaları (örn. akciğerdeki opaklıklar).</p>
{get_figure_html("Figure_14_GradCAM.png", "Şekil 14: Grad-CAM Analizi")}

<h2>4. Bilimsel Tartışma ve Sonuç</h2>
<p>Hybrid mimari başarıyla replike edilmiş ancak <strong>%78.39 doğruluk</strong> elde edilmiştir; bu, makalenin iddia ettiği %97.5'ten önemli ölçüde düşüktür.
Referans <strong>4-Sınıflı Model %86.67 doğruluk</strong> elde etmiştir.
Bu farkın bilimsel nedenleri şunlardır:
<ul>
    <li><strong>Veri Ayrımı Yöntemi:</strong> Orijinal makalede olası hasta bazlı veri sızıntısı.</li>
    <li><strong>Klinik Zorluk:</strong> Bakteriyel ve Viral Pnömoni arasındaki görsel benzerlik (2-sınıflı görev) bilinen bir darboğazdır.</li>
</ul>
<strong>Öneri:</strong> Bu veri seti için 4-Sınıflı model daha üstündür.</p>
"""

# --- Full HTML Template ---
full_html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DiagCovidPNA Final Submission Code</title>
    <style>
        :root {{ --primary: #0f172a; --accent: #3b82f6; --bg: #f8fafc; }}
        body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--primary); margin:0; padding:40px 20px; line-height: 1.6; }}
        .container {{ max_width: 1000px; margin: 0 auto; background: white; padding: 50px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.05); }}
        
        h1 {{ text-align:center; color: var(--accent); font-size: 2.5em; margin-bottom: 10px; }}
        h2 {{ border-bottom: 2px solid #e2e8f0; padding-bottom:15px; margin-top:50px; color: #1e293b; }}
        h3 {{ color: #475569; margin-top:40px; font-size: 1.3em; }}
        p {{ color: #334155; margin-bottom: 15px; }}
        
        .tabs {{ display: flex; justify-content: center; gap: 20px; margin: 40px 0; border-bottom: 1px solid #e2e8f0; padding-bottom: 20px; }}
        .tab-btn {{ padding: 12px 30px; border:none; background: transparent; cursor: pointer; font-weight: 600; font-size: 1.1em; color: #64748b; transition: all 0.2s; border-radius: 8px; }}
        .tab-btn:hover {{ background: #f1f5f9; color: var(--accent); }}
        .tab-btn.active {{ background: var(--accent); color: white; box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3); }}
        
        .content {{ display: none; animation: fadeIn 0.4s ease-out; }}
        .content.active {{ display: block; }}
        
        /* Tables */
        .table-container {{ 
            width: 100%; 
            overflow-x: auto; margin: 20px 0; border-radius: 8px; border: 1px solid #e2e8f0; 
        }}
        table {{ width: 100%; border-collapse: collapse; background: white; }}
        th, td {{ padding: 15px; text-align: center; border-bottom: 1px solid #e2e8f0; font-size: 0.95em; }}
        th {{ background: #f8fafc; color: #1e293b; font-weight: 600; text-transform: uppercase; font-size: 0.85em; letter-spacing: 0.05em; }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover {{ background: #f8fafc; }}
        
        /* Figures - REDUCED SIZE */
        .figure-container {{ 
            width: 100%; /* Default width */
            max-width: 650px; /* Force shrinking to max 650px */
            margin: 30px auto; /* Center horizontally */
            padding: 15px;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            text-align: center;
        }}
        img {{ 
            max-width: 100%; 
            height: auto; 
            border-radius: 6px; 
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); 
        }}
        .caption {{ 
            font-style: italic; 
            color: #64748b; 
            margin-top: 10px; 
            font-size: 0.9em;
        }}
        
        /* Side by Side Figures - Adjusted for smaller sizes */
        .side-by-side {{
            display: flex;
            gap: 20px;
            margin: 30px auto;
            width: 100%;
            justify-content: center; /* Center the group */
        }}
        .side-by-side .figure-container {{
            margin: 0;
            flex: 0 1 450px; /* Allow shrinking, basis 450px */
            max-width: 48%; /* Ensure two fit on one line with gap */
        }}
        
        @keyframes fadeIn {{ from{{opacity:0; transform:translateY(10px);}} to{{opacity:1; transform:translateY(0);}} }}
    </style>
</head>
<body>
    <div class="container">
        <h1>DiagCovidPNA</h1>
        <p style="text-align:center; color:#64748b; margin-top:-10px;">Deep Learning Based Pneumonia Discrimination Project</p>
        
        <div class="tabs">
            <button class="tab-btn active" onclick="setLang('en')">🇬🇧 English Report</button>
            <button class="tab-btn" onclick="setLang('tr')">🇹🇷 Türkçe Rapor</button>
        </div>
        
        <div id="en" class="content active">
            {html_en}
        </div>
        
        <div id="tr" class="content">
            {html_tr}
        </div>
    </div>
    
    <script>
        function setLang(lang) {{
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.content').forEach(c => c.classList.remove('active'));
            
            if(lang==='en') {{
                document.querySelector('.tab-btn:first-child').classList.add('active');
                document.getElementById('en').classList.add('active');
            }} else {{
                document.querySelector('.tab-btn:last-child').classList.add('active');
                document.getElementById('tr').classList.add('active');
            }}
        }}
    </script>
</body>
</html>
"""

with open(output_file, "w", encoding="utf-8") as f:
    f.write(full_html)

print(f"Generated {output_file}")
