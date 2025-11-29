# Data Dictionary - Medical Prescription Prediction

## Dataset Overview
- **Total Samples**: 390 medical visits
- **Unique Doctors**: 253 healthcare providers
- **Features**: 7 independent variables
- **Target Variable**: 1 binary outcome (write)
- **Missing Values**: 0 (100% complete)

---

## Target Variable

### Prescription Status (write)
**Type**: Binary (0 or 1)

| Value | Meaning | Count | Percentage |
|-------|---------|-------|------------|
| **1** | Prescriber | 229 | 58.7% |
| **0** | Non-Prescriber | 161 | 41.3% |

**Insight**: Majority of doctors (58.7%) prescribe the products, indicating market penetration success.

---

## Feature Variables

### 1. Medicine Type (medicine)
**Type**: Categorical (6 values)

| Medicine | Count | Percentage |
|----------|-------|------------|
| type1 | 157 | 40.3% |
| type4 | 72 | 18.5% |
| type2 | 52 | 13.3% |
| type5 | 45 | 11.5% |
| type6 | 33 | 8.5% |
| type3 | 31 | 7.9% |

**Insight**: Type1 is the primary product focus (40.3% of promotions).

---

### 2. Drug Price (price)
**Type**: Numeric (Continuous)

| Statistic | Value |
|-----------|-------|
| Mean | $35.72 |
| Median | $36.00 |
| Min | $20.00 |
| Max | $45.00 |
| Range | $25.00 |

**Correlation with Target**: -0.015 (negligible)

**Insight**: Price has minimal direct impact on prescription decisions.

---

### 3. Examination Price (exam_price)
**Type**: Numeric (Continuous)

| Statistic | Value |
|-----------|-------|
| Mean | $121.21 |
| Median | $80.00 |
| Min | $30.00 |
| Max | $350.00 |
| Range | $320.00 |

**Correlation with Target**: **-0.312** (strong negative)

**Insight**: Lower exam fees correlate with higher prescriptions (likely higher patient volume).

---

### 4. Doctor Classification (dr_class)
**Type**: Categorical (Binary)

| Class | Description | Count | Percentage | Rx Rate |
|-------|-------------|-------|------------|---------|
| **b** | Mid-tier doctors | 224 | 57.4% | **76.3%** ⭐ |
| **a** | High-tier doctors | 166 | 42.6% | **34.9%** |

**KEY INSIGHT**: Class B doctors are **2.2× more likely** to prescribe!

---

### 5. Facility Type (clinic_hos)
**Type**: Categorical (Binary)

| Facility | Count | Percentage | Rx Rate |
|----------|-------|------------|---------|
| Hospital | 197 | 50.5% | **62.4%** |
| Clinic | 193 | 49.5% | **54.9%** |

**Insight**: Hospital-based doctors prescribe 7.5% more frequently.

---

### 6. Geographic Area (area)
**Type**: Categorical (8 values)

| Area | Count | Percentage |
|------|-------|------------|
| area2 | 80 | 20.5% |
| area8 | 80 | 20.5% |
| area5 | 62 | 15.9% |
| area6 | 57 | 14.6% |
| area1 | 50 | 12.8% |
| area7 | 27 | 6.9% |
| area3 | 21 | 5.4% |
| area4 | 13 | 3.3% |

**Insight**: Areas 2 & 8 receive highest coverage. Areas 3 & 4 are underserved (growth opportunity).

---

### 7. Medical Specialty (speciality)
**Type**: Categorical (11 values)

| Specialty | Code | Count | % | Rx Rate |
|-----------|------|-------|---|---------|
| Internal Medicine | im | 146 | 37.4% | N/A |
| Cardiology | cd | 48 | 12.3% | N/A |
| Surgery | sur | 40 | 10.3% | N/A |
| GIT | git | 33 | 8.5% | N/A |
| General Practice | gp | 30 | 7.7% | **80.0%** ⭐ |
| Chest | chest | 28 | 7.2% | **82.1%** 🔥 |
| Orthopedic | or | 19 | 4.9% | **68.4%** |

**Top Prescribing Specialties:**
1. Chest (82.1%)
2. General Practice (80.0%)
3. Orthopedic (68.4%)

---

## Feature Importance (Post-Selection)

Top 10 features selected for model training:

| Rank | Feature | Importance | Description |
|------|---------|-----------|-------------|
| 1 | exam_price | 18% | Consultation fee |
| 2 | dr_class_b | 15% | Mid-tier doctor flag |
| 3 | price | 14% | Drug price |
| 4 | speciality_sur | 12% | Surgery specialist |
| 5 | medicine_type3 | 11% | Specific drug type |
| 6 | medicine_type4 | 10% | Specific drug type |
| 7 | speciality_ent | 8% | ENT specialist |
| 8 | area_area8 | 7% | Geographic territory |
| 9 | area_area7 | 6% | Geographic territory |
| 10 | area_area5 | 5% | Geographic territory |

---

## Key Correlations with Target

| Feature | Correlation | Interpretation |
|---------|-------------|-----------------|
| exam_price | -0.312 | Moderate negative |
| price | -0.015 | Negligible |

---

## Data Quality

- **Completeness**: 100% (0 missing values)
- **Duplicates**: None detected
- **Outliers**: Naturally distributed (no anomalies)
- **Data Integrity**: All categorical values valid
- **Collection**: Field visits by medical representatives

---

## Privacy & Anonymization

✅ **Anonymized Features**:
- Medicine names → type1-type6
- Geographic locations → area1-area8
- Doctor identities → removed
- Personal information → not collected

✅ **Compliance**: No PII, no patient data, educational use only

---

## Usage Guidelines

This data dictionary should be referenced when:
1. Building prediction models
2. Creating visualizations
3. Understanding feature relationships
4. Interpreting model results
5. Making business recommendations

---

**Last Updated**: November 28, 2025
