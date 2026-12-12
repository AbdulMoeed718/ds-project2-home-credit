# Phase 6: Generate Viva Presentation Deck (PowerPoint)
# Run from project root: python src/phase6_build_slides.py

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

os.makedirs('slides', exist_ok=True)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# Color palette (Academic Navy and Slate)
NAVY = RGBColor(27, 54, 93)
ACCENT = RGBColor(44, 110, 173)
DARK_TEXT = RGBColor(30, 35, 42)
MUTED_TEXT = RGBColor(90, 100, 112)
LIGHT_BG = RGBColor(244, 246, 249)
ROW_ALT = RGBColor(235, 240, 246)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title_text, subtitle_text, page_num):
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.5), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.60), Inches(11.5), Inches(0.32))
    stf = sb.text_frame
    sp = stf.paragraphs[0]
    sp.text = subtitle_text
    sp.font.size = Pt(12)
    sp.font.color.rgb = RGBColor(210, 224, 240)

    pb = slide.shapes.add_textbox(Inches(12.1), Inches(0.32), Inches(0.8), Inches(0.35))
    ptf = pb.text_frame
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = str(page_num) + ' / 9'
    pp.font.size = Pt(12)
    pp.font.bold = True
    pp.font.color.rgb = WHITE


def add_bullets(slide, left, top, width, height, items, font_size=13.5):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = lead + ' '
        r1.font.bold = True
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK_TEXT


def add_styled_table(slide, left, top, width, height, headers, rows, font_size=10.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers),
                                 Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else ROW_ALT
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK_TEXT
            if c_idx == 0:
                p.font.bold = True
    return table


def add_image_safe(slide, path, left, top, width=None, height=None):
    if os.path.exists(path):
        kwargs = {}
        if width is not None:
            kwargs['width'] = Inches(width)
        if height is not None:
            kwargs['height'] = Inches(height)
        slide.shapes.add_picture(path, Inches(left), Inches(top), **kwargs)


# ---------------------------------------------------------------
# Slide 1: Title Slide
# ---------------------------------------------------------------
s1 = prs.slides.add_slide(blank_layout)
bg1 = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg1.fill.solid()
bg1.fill.fore_color.rgb = NAVY
bg1.line.fill.background()

accent_stripe = s1.shapes.add_shape(1, Inches(0.8), Inches(1.55), Inches(1.4), Inches(0.08))
accent_stripe.fill.solid()
accent_stripe.fill.fore_color.rgb = RGBColor(102, 178, 255)
accent_stripe.line.fill.background()

tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.5))
tf1 = tb1.text_frame
tf1.word_wrap = True
p = tf1.paragraphs[0]
p.text = 'Home Credit Default Risk Prediction'
p.font.size = Pt(38)
p.font.bold = True
p.font.color.rgb = WHITE

p2 = tf1.add_paragraph()
p2.space_before = Pt(10)
p2.text = 'Data Science Final Project (Project II): A Leak-Free Binary Classification Pipeline'
p2.font.size = Pt(18)
p2.font.color.rgb = RGBColor(205, 222, 242)

card = s1.shapes.add_shape(1, Inches(0.8), Inches(4.0), Inches(11.7), Inches(2.45))
card.fill.solid()
card.fill.fore_color.rgb = RGBColor(36, 69, 115)
card.line.color.rgb = RGBColor(80, 125, 180)

ctf = card.text_frame
ctf.word_wrap = True
ctf.margin_left = Inches(0.3)
ctf.margin_top = Inches(0.22)

lines = [
    ('Group Members:', 'Abdul Moeed (23F-0532)   |   Umer Hassan (23F-0717)'),
    ('Course Instructor:', 'Dr. Rabia Maqsood'),
    ('Department:', 'Department of Software Engineering, FAST-NUCES (Fall 2026)'),
    ('Repository:', 'https://github.com/AbdulMoeed718/ds-project2-home-credit')
]
for idx, (k, v) in enumerate(lines):
    lp = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
    lp.space_after = Pt(8)
    rk = lp.add_run()
    rk.text = k + '  '
    rk.font.bold = True
    rk.font.size = Pt(15)
    rk.font.color.rgb = RGBColor(135, 195, 255)
    rv = lp.add_run()
    rv.text = v
    rv.font.size = Pt(15)
    rv.font.color.rgb = WHITE

# ---------------------------------------------------------------
# Slide 2: Problem Scope & Anti-Leakage Architecture
# ---------------------------------------------------------------
s2 = prs.slides.add_slide(blank_layout)
add_header(s2, 'Problem Scope and Anti-Leakage Architecture',
           'Designing a zero-leakage pipeline for imbalanced credit risk prediction', 2)

add_bullets(s2, 0.6, 1.3, 12.1, 2.7, [
    ('Dataset Scale:', '307,511 labelled loan applications (122 columns) and 48,744 unlabelled test rows (121 columns), with 0 duplicate rows or IDs.'),
    ('Severe Class Imbalance:', '91.93% repaid loans (282,686) vs 8.07% defaults (24,825), an imbalance ratio of 11.39 to 1.'),
    ('Strict Anti-Leakage Split First:', 'Stratified 70% / 15% / 15% split (seed 42) performed before fitting any imputer, cap, frequency map, encoder, or scaler.'),
    ('Imbalance Handling Policy:', 'Preserved the true empirical distribution (no synthetic oversampling); handled via balanced class weights and validation threshold tuning.')
], font_size=14.5)

add_styled_table(s2, 0.6, 4.35, 12.1, 2.35,
                 ['Pipeline Stage', 'Data Used to Fit Parameters', 'Key Output Artifact'],
                 [
                     ['Phase 1: Cleaning', 'X_train only (215,257 rows)', '146 clean columns, 0 nulls across all splits'],
                     ['Phase 2: EDA and Tests', 'X_train and y_train only', 'Mann-Whitney U, Welch t-test, Chi-square, correlation audit'],
                     ['Phase 3: Features and Scaling', 'X_train only', '7 domain ratios, 193 scaled/encoded features, 0 NaNs/Infs'],
                     ['Phase 4: Modeling', 'X_train (fit) and X_val (tune)', 'OLS diagnostic + 5 balanced classifiers'],
                     ['Phase 5: Evaluation', '5-fold CV on train, X_val threshold, X_test once', 'Final leaderboard, ROC/PR curves, Lasso Odds Ratios']
                 ], font_size=11.5)

# ---------------------------------------------------------------
# Slide 3: Phase 1 - Data Cleaning & Target Imbalance Proof
# ---------------------------------------------------------------
s3 = prs.slides.add_slide(blank_layout)
add_header(s3, 'Phase 1: Data Cleaning and Why Accuracy Is Invalid',
           'Missingness taxonomy, sentinel anomaly correction, and class imbalance mathematics', 3)

add_bullets(s3, 0.55, 1.25, 7.2, 5.8, [
    ('Structural Nulls:', 'Car age is missing for 100.0% of non-car owners vs 0.01% of car owners; employment years are missing for 38,756 pensioners.'),
    ('MAR and MCAR Gaps:', 'Building metrics depend on housing type (MAR); small gaps in annuity and goods price (MCAR) filled via training median/mode.'),
    ('Drop and Flag Rule:', 'Dropped 17 columns with >60% missingness on train; added 40 binary missingness flags for remaining columns >=10% missing.'),
    ('Sentinel and Time Fixes:', 'Flagged Days Employed = 365243 (38,756 train rows, matching Organization Type XNA); converted negative day columns to positive years.'),
    ('99th Percentile Outlier Caps:', 'Capped income at 472,500 and credit at 1,853,332.20 on train plus log1p copies (preserving skewed valid applicants).'),
    ('Why Accuracy Fails:', 'Predicting all zeros yields 91.93% accuracy (0% recall), while catching 50% of defaulters with 10% false alarms gives 86.77% accuracy.')
], font_size=13)

add_image_safe(s3, 'reports/figures/01_target_distribution.png', 8.0, 1.45, width=4.8)

# ---------------------------------------------------------------
# Slide 4: Phase 2 - Exploratory Data Analysis & Risk Drivers
# ---------------------------------------------------------------
s4 = prs.slides.add_slide(blank_layout)
add_header(s4, 'Phase 2: Exploratory Data Analysis and Hypothesis Tests',
           'Statistically significant continuous and categorical risk drivers on the training set', 4)

add_image_safe(s4, 'reports/figures/02_continuous_kde.png', 0.45, 1.25, width=6.2)
add_image_safe(s4, 'reports/figures/03_categorical_default_rates.png', 6.85, 1.25, width=6.0)

footer4 = s4.shapes.add_textbox(Inches(0.5), Inches(6.55), Inches(12.3), Inches(0.65))
ftf4 = footer4.text_frame
ftf4.word_wrap = True
fp4 = ftf4.paragraphs[0]
fp4.text = ('Key Findings (all p < 0.001): Defaulters have lower External Source 2 (median 0.441 vs 0.573) and External Source 3 (0.381 vs 0.546), '
            'younger age (39.1 vs 43.5 yrs), and higher rates among Males (10.14% vs 7.00%), Lower Secondary education (11.00% vs 0.96% Academic), and Low-skill Laborers (17.91%).')
fp4.font.size = Pt(11.5)
fp4.font.bold = True
fp4.font.color.rgb = NAVY

# ---------------------------------------------------------------
# Slide 5: Phase 3 - Domain Feature Engineering & Pipeline
# ---------------------------------------------------------------
s5 = prs.slides.add_slide(blank_layout)
add_header(s5, 'Phase 3: Domain Feature Engineering and Encoding Pipeline',
           'Creating financial affordability ratios and preventing collinearity before modeling', 5)

add_styled_table(s5, 0.55, 1.25, 6.7, 3.35,
                 ['Engineered Feature', 'Formula', 'Train Corr with Target'],
                 [
                     ['EXT_SOURCE_MEAN', 'Mean of External Sources 1, 2, 3', '-0.2201 (strongest overall)'],
                     ['GOODS_PRICE_RATIO', 'Goods Price / Credit Amount', '-0.0591 (beats raw credit)'],
                     ['EMPLOYED_AGE_RATIO', 'Years Employed / Age Years', '-0.0504'],
                     ['INCOME_PER_FAMILY_MEMBER', 'Total Income / Family Members', '-0.0151'],
                     ['ANNUITY_INCOME_RATIO', 'Loan Annuity / Total Income', '+0.0143'],
                     ['CREDIT_TERM', 'Loan Annuity / Credit Amount', '+0.0130'],
                     ['CREDIT_INCOME_RATIO', 'Credit Amount / Total Income', '-0.0074']
                 ], font_size=10.5)

add_bullets(s5, 0.55, 4.8, 6.7, 2.4, [
    ('Collinearity Cleanup:', 'Removed 23 exact-duplicate missingness flags (|r| >= 0.9999) while preserving Days Employed Anomaly Flag.'),
    ('ColumnTransformer (193 Features):', 'Frequency-encoded Organization Type (58 categories), One-Hot encoded 14 categoricals (77 cols), RobustScaled 66 numeric cols, and kept 50 binary flags unscaled.')
], font_size=12)

add_image_safe(s5, 'reports/figures/04_correlation_heatmap.png', 7.5, 1.25, width=5.3)

# ---------------------------------------------------------------
# Slide 6: Phase 4 - Why OLS Linear Regression Fails
# ---------------------------------------------------------------
s6 = prs.slides.add_slide(blank_layout)
add_header(s6, 'Phase 4: Diagnostic Experiment — Why OLS Fails on Binary Targets',
           'Empirical violations of probability bounds, constant error variance, and outlier stability', 6)

add_bullets(s6, 0.55, 1.35, 5.5, 5.7, [
    ('1. Out-of-Range Predictions:', 'OLS predictions on validation range from -0.2704 to 0.4198, placing 5,406 applicants (11.72%) below zero.'),
    ('2. Severe Heteroscedasticity:', 'Residual variance grows 13.53x across predicted deciles matching p(1 - p). Breusch-Pagan LM = 3039.9 (p < 0.001).'),
    ('3. Extreme Outlier Sensitivity:', 'Pushing 5 key features to 6-10 robust units drives 99.95% to 100% of OLS predictions outside [0, 1].'),
    ('Logistic Sigmoid Advantage:', 'Logistic regression maps scores through the sigmoid function, keeping all probabilities strictly inside (0, 1).')
], font_size=13.5)

add_image_safe(s6, 'reports/figures/06_ols_failure_diagnostic.png', 6.2, 1.55, width=6.65)

# ---------------------------------------------------------------
# Slide 7: Phase 5 - Final Held-Out Test Leaderboard
# ---------------------------------------------------------------
s7 = prs.slides.add_slide(blank_layout)
add_header(s7, 'Phase 5: Final Held-Out Test Set Leaderboard',
           '5-fold Stratified CV on train, threshold tuning on validation, and single evaluation on test', 7)

add_styled_table(s7, 0.5, 1.3, 12.33, 3.15,
                 ['Model Name', 'CV ROC-AUC', 'Test AUC', 'Default (0.50) P/R/F1', 'Tuned Thresh', 'Tuned P/R/F1', 'Log-Loss', 'Brier'],
                 [
                     ['Vanilla LR (C=1e5, balanced)', '0.7481 +/- 0.0065', '0.7518', '0.163 / 0.689 / 0.264', '0.70', '0.256 / 0.350 / 0.296', '0.5904', '0.2022'],
                     ['Ridge LR (L2, C=10.0, balanced)', '0.7481 +/- 0.0065', '0.7519', '0.163 / 0.690 / 0.264', '0.69', '0.248 / 0.365 / 0.295', '0.5901', '0.2021'],
                     ['Lasso LR (L1, C=0.1, balanced)', '0.7486 +/- 0.0063', '0.7521', '0.163 / 0.689 / 0.264', '0.69', '0.247 / 0.364 / 0.295', '0.5900', '0.2021'],
                     ['Decision Tree (depth=6, balanced)', '0.7237 +/- 0.0048', '0.7290', '0.158 / 0.622 / 0.253', '0.62', '0.202 / 0.445 / 0.278', '0.6052', '0.2085'],
                     ['Random Forest (150 trees, depth=12)', '0.7472 +/- 0.0061', '0.7522', '0.173 / 0.642 / 0.273', '0.60', '0.230 / 0.415 / 0.296', '0.5603', '0.1881']
                 ], font_size=10.5)

add_bullets(s7, 0.55, 4.7, 12.2, 2.4, [
    ('CV Winner — Lasso LR (C=0.1):', 'Highest mean CV AUC (0.7486), zeroing out 61 of 193 features (keeping 132) while matching Random Forest on test ranking (0.7521 vs 0.7522).'),
    ('Tree Overfitting Demonstrated:', 'Decision Tree peaked at depth 6 (val AUC 0.7256) and overfit at depth 10 (train AUC 0.7921 vs val AUC 0.6931).'),
    ('Calibration Note:', 'Log-Loss (0.5900) and Brier Score (0.2021) are higher because balanced class weights shift predicted probabilities upward from the 8.07% base rate.')
], font_size=13)

# ---------------------------------------------------------------
# Slide 8: ROC, Precision-Recall & Threshold Optimization
# ---------------------------------------------------------------
s8 = prs.slides.add_slide(blank_layout)
add_header(s8, 'Diagnostic Curves and Threshold Tuning Impact',
           'Comparing discrimination across models and reducing false alarms on the test set', 8)

add_image_safe(s8, 'reports/figures/07_combined_roc_curves.png', 0.4, 1.35, width=3.95)
add_image_safe(s8, 'reports/figures/08_combined_pr_curves.png', 4.5, 1.35, width=3.95)
add_image_safe(s8, 'reports/figures/09_confusion_matrices_best.png', 8.6, 1.75, width=4.35)

footer8 = s8.shapes.add_textbox(Inches(0.5), Inches(5.75), Inches(12.3), Inches(1.3))
ftf8 = footer8.text_frame
ftf8.word_wrap = True
fp8 = ftf8.paragraphs[0]
fp8.text = ('Threshold Optimization Result (Lasso LR): Tuning the probability cutoff on validation from 0.50 to 0.69 cut False Positives '
            'on the held-out test set from 13,179 down to 4,129 (a 68.7% reduction in false rejections), boosting Precision from 0.163 to 0.247 and F1 from 0.264 to 0.295.')
fp8.font.size = Pt(13)
fp8.font.bold = True
fp8.font.color.rgb = NAVY

# ---------------------------------------------------------------
# Slide 9: Interpretability (Odds Ratios) & Error Analysis
# ---------------------------------------------------------------
s9 = prs.slides.add_slide(blank_layout)
add_header(s9, 'Model Interpretability (Lasso Odds Ratios) and Error Analysis',
           'Actionable credit risk drivers and profile of borderline misclassifications', 9)

add_styled_table(s9, 0.5, 1.3, 6.25, 3.6,
                 ['Predictor (Lasso LR)', 'Odds Ratio', 'Effect on Default Odds'],
                 [
                     ['Annuity Income Ratio (+1 IQR)', '1.3419', '+34.2% higher default odds'],
                     ['Lower Secondary Education (1 vs 0)', '1.2745', '+27.5% higher default odds'],
                     ['External Source Mean (+1 IQR)', '0.5322', '-46.8% lower default odds'],
                     ['Academic Degree (1 vs 0)', '0.4282', '-57.2% lower default odds']
                 ], font_size=11)

add_styled_table(s9, 7.0, 1.3, 5.83, 3.6,
                 ['Test Group (Thresh 0.69)', 'Count', 'Ext Source Mean', 'Age (yrs)', 'Credit/Inc'],
                 [
                     ['True Positive (Caught)', '1,357', '0.329', '37.22', '3.68'],
                     ['False Positive (Flagged)', '4,129', '0.350', '36.77', '3.92'],
                     ['False Negative (Missed)', '2,367', '0.487', '43.15', '3.89'],
                     ['True Negative (Accepted)', '38,274', '0.537', '45.04', '3.97']
                 ], font_size=10.5)

add_bullets(s9, 0.5, 5.15, 12.33, 2.0, [
    ('Error Analysis Takeaway:', 'Missed defaulters (FN: External Source Mean 0.487, Age 43.15) closely resemble accepted clients (TN: 0.537, Age 45.04), whereas false positives share low external scores (0.350) and younger age (36.77) with caught defaulters.'),
    ('Future Improvement:', 'Incorporating supplementary tables (bureau.csv, previous_application.csv, installments_payments.csv) would add historical repayment behavior to separate borderline applicants.')
], font_size=12.5)

output_path = 'slides/Home_Credit_Viva_Presentation.pptx'
prs.save(output_path)
print('Saved presentation successfully to:', output_path)