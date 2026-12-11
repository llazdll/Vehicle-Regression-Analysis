# Vehicle Silhouettes: Logistic Regression Analysis 

All results below come from the R output of the analysis (`nnet::multinom`, `MASS::polr`, `glm`) run on a stratified 70% / 30% train–test split of `vehicle.csv`.

---

## 1. Data and Setup

**Dataset:** `vehicle.csv`, 564 observations. Geometric features extracted from the silhouettes of four vehicle types (a classic computer-vision dataset).

| Variable | Description |
|---|---|
| `Comp` | Compactness: shows how compact the shape is (perimeter² / area). The larger the value, the more compact the shape |
| `Circ` | Circularity: how close the shape is to a perfect circle |
| `RR` | Radius ratio: the ratio of the shape's largest radius to its smallest radius |
| `Elong` | Elongation: how elongated the shape is (buses and cars are more elongated) |
| `class` | Vehicle type: `bus`, `opel`, `saab`, `van` (4 levels, nominal) |
| `Circ_Level` | Circularity level: `Low` < `Medium` < `High` (ordinal) |
| `is_van` | Binary indicator: 1 = van, 0 = bus / opel / saab |

**Class balance:** bus 148, van 140, opel 140, saab 136 (about 25% each).

**Data split:** stratified 70% train / 30% test on `class` using `caret::createDataPartition` with `set.seed(42)`. Stratification keeps the class proportions the same in both sets.

| Set | n | bus | opel | saab | van |
|---|---|---|---|---|---|
| Train | 396 | 104 | 98 | 96 | 98 |
| Test | 168 | 44 | 42 | 40 | 42 |

```r
library(nnet)    # multinom
library(MASS)    # polr
library(caret)   # createDataPartition

df <- read.csv("vehicle.csv", stringsAsFactors = FALSE)
df$class      <- factor(df$class, levels = c("bus", "opel", "saab", "van"))  # bus = baseline
df$Circ_Level <- factor(df$Circ_Level, levels = c("Low", "Medium", "High"), ordered = TRUE)
df$is_van     <- as.integer(df$class == "van")

set.seed(42)
idx   <- createDataPartition(df$class, p = 0.70, list = FALSE)
train <- df[idx, ]
test  <- df[-idx, ]
```

---

## 2. Exercise 1: Multinomial (Nominal) Logistic Regression

**Goal:** predict vehicle type (`class`, 4 unordered levels) from `Comp`, `Circ`, `Elong`, with **bus** as the baseline (reference) group.

```r
m1 <- multinom(class ~ Comp + Circ + Elong, data = train)
summary(m1)
```

### 2.1 Model fit

The optimizer converged (final value 420.91). Residual deviance = 841.82, AIC = 865.82.

### 2.2 Coefficients (log-odds vs. bus)

| Class | Intercept | Comp | Circ | Elong |
|---|---|---|---|---|
| opel | -3.6516 | 0.0389 | 0.0215 | -0.0270 |
| saab | -18.5296 | 0.1871 | -0.0661 | 0.0966 |
| van | -77.0585 | 0.2992 | 0.4097 | 0.7279 |

### 2.3 Wald p-values (z = coefficient / standard error)

| Class | Intercept | Comp | Circ | Elong |
|---|---|---|---|---|
| opel | 0.4830 | 0.2467 | 0.5901 | 0.5762 |
| saab | 0.0001 | 1.0e-08 | 0.0945 | 0.0291 |
| van | ~0 | ~0 | 8.8e-13 | ~0 |

### 2.4 Odds ratios, exp(coef), with 95% confidence intervals

| Class | Predictor | OR | 95% CI |
|---|---|---|---|
| opel | Comp | 1.040 | (0.973, 1.110) |
| opel | Circ | 1.022 | (0.945, 1.105) |
| opel | Elong | 0.973 | (0.886, 1.070) |
| saab | Comp | 1.206 | (1.131, 1.286) |
| saab | Circ | 0.936 | (0.866, 1.011) |
| saab | Elong | 1.101 | (1.010, 1.201) |
| van | Comp | **1.349** | (1.278, 1.423) |
| van | Circ | 1.506 | (1.346, 1.686) |
| van | Elong | 2.071 | (1.930, 2.222) |

(Intercept odds ratios are omitted: they are extremely large or small because the predictors are far from zero on their scale, and they have no practical interpretation.)

### 2.5 Interpretation: odds ratio of `Comp` for van vs. bus

```r
beta_van <- coef(m1)["van", "Comp"]   # 0.2992
OR_van   <- exp(beta_van)             # 1.3488
```

The coefficient is 0.299, so **OR = exp(0.299) = 1.349** (95% CI: 1.28 to 1.42, p < 0.001).

Holding `Circ` and `Elong` fixed, each one-unit increase in `Comp` multiplies the odds of a vehicle being a **van rather than a bus** by about 1.35, i.e. the odds increase by roughly **35%**. Because the confidence interval lies entirely above 1, the effect is statistically significant: vans have more compact silhouettes than buses.

**Other observations:**

- For **van**, all three predictors are significant; `Elong` is the strongest (OR ≈ 2.07).
- For **saab**, `Comp` (p ≈ 1e-08) and `Elong` (p = 0.029) are significant; `Circ` is not (p = 0.095).
- For **opel**, no predictor is significant relative to bus, so these three features do not separate opel from bus.

### 2.6 Prediction on the test set

```r
pred1 <- predict(m1, newdata = test, type = "class")
cm1   <- table(Actual = test$class, Predicted = pred1)
acc1  <- sum(diag(cm1)) / sum(cm1)
```

**Confusion matrix (rows = Actual, columns = Predicted):**

| Actual \ Predicted | bus | opel | saab | van |
|---|---|---|---|---|
| **bus** | 22 | 10 | 9 | 3 |
| **opel** | 15 | 10 | 10 | 7 |
| **saab** | 6 | 7 | 20 | 7 |
| **van** | 5 | 0 | 2 | 35 |

### 2.7 Overall accuracy

**Accuracy = (22 + 10 + 20 + 35) / 168 = 87 / 168 = 0.5179 (about 51.8%).**

Per-class recall (correct / actual total):

| Class | Correct | Recall |
|---|---|---|
| bus | 22 / 44 | 50% |
| opel | 10 / 42 | 24% |
| saab | 20 / 40 | 50% |
| van | 35 / 42 | 83% |

**Comment:** The model is far better than random guessing (25% for four balanced classes) but only moderate overall. Vans are identified best. Opel is identified worst and is frequently confused with bus and saab, which matches the coefficient table, where no predictor separates opel from bus.

---

## 3. Exercise 2: Ordinal Logistic Regression

**Goal:** model the ordered response `Circ_Level` (Low < Medium < High) using `Comp`, `Elong`, `RR`.

```r
m2 <- polr(Circ_Level ~ Comp + Elong + RR, data = train, Hess = TRUE)
summary(m2)
tv <- coef(summary(m2))[, "t value"]
abs(tv) > 1.96
exp(coef(m2))
```

### 3.1 Model output

| Term | Value | Std. Error | t value |
|---|---|---|---|
| Comp | 0.04460 | 0.027167 | 1.642 |
| Elong | -0.40709 | 0.043298 | -9.402 |
| RR | -0.02714 | 0.007716 | -3.517 |
| Low\|Medium (threshold) | -18.2096 | 3.8390 | -4.743 |
| Medium\|High (threshold) | -15.3868 | 3.8080 | -4.041 |

Residual deviance = 507.19, AIC = 517.19.

### 3.2 t values and significance (|t| > 1.96)

| Variable | t value | Significant? |
|---|---|---|
| Comp | 1.642 | **No** (p ≈ 0.10) |
| Elong | -9.402 | **Yes** (p < 0.001) |
| RR | -3.517 | **Yes** (p ≈ 0.0004) |

**`Elong` and `RR` are significant at the 5% level; `Comp` is not** (it would be significant only at the 10% level). The two threshold (intercept) rows are cut-points of the model and are not interpreted as variable effects.

### 3.3 Odds ratios, exp(coef)

| Variable | OR |
|---|---|
| Comp | 1.0456 |
| Elong | 0.6656 |
| RR | 0.9732 |

**Interpretation of `Comp` (OR = 1.046):** `polr` fits the proportional-odds model logit P(Y ≤ k) = ζ_k − η, so a positive coefficient means a tendency toward higher categories. Holding `Elong` and `RR` fixed, each one-unit increase in `Comp` multiplies the odds of being in a higher circularity level (rather than a lower one) by 1.046, an increase of about **4.6%**. Under the proportional-odds assumption this ratio is the same at both cut-points (Low vs. Medium/High, and Low/Medium vs. High). For a 10-unit increase in `Comp` the odds are multiplied by about 1.56. However, since `Comp` is **not statistically significant** (t = 1.64), this effect cannot be distinguished from zero and should be reported with caution.

**Other effects:**

- `Elong` (OR = 0.666): each extra unit of elongation lowers the odds of a higher circularity level by about 33%. More elongated shapes are less circular, which is geometrically sensible.
- `RR` (OR = 0.973): each extra unit of radius ratio lowers the odds of a higher circularity level by about 2.7%.

**Note:** `Circ_Level` is derived from `Circ`, but `Circ` is not among the predictors in this model, so there is no information leakage.

---

## 4. Exercise 3: Binary Logistic Regression (GLM) and Evaluation Metrics

**Goal:** classify van (1) vs. non-van (0) using `Comp`, `Circ`, `Elong`.

```r
# is_van was created on the full data before the split (see Setup)
m3   <- glm(is_van ~ Comp + Circ + Elong, data = train, family = binomial)
prob <- predict(m3, newdata = test, type = "response")
pred <- ifelse(prob >= 0.5, 1, 0)

cm3 <- table(Actual    = factor(test$is_van, levels = c(0, 1)),
             Predicted = factor(pred,        levels = c(0, 1)))
```

### 4.1 Model output

| Term | Estimate | Std. Error | z value | p-value | OR = exp(coef) |
|---|---|---|---|---|---|
| (Intercept) | -70.3176 | 8.9112 | -7.891 | 3.0e-15 | n/a |
| Comp | 0.2145 | 0.0370 | 5.804 | 6.5e-09 | 1.239 |
| Circ | 0.4344 | 0.0763 | 5.694 | 1.2e-08 | 1.544 |
| Elong | 0.7017 | 0.0834 | 8.410 | < 2e-16 | 2.017 |

Null deviance = 443.16 (395 df), residual deviance = 237.57 (392 df), AIC = 245.57, 6 Fisher scoring iterations.

All three predictors are highly significant (p < 0.001). Holding the others fixed, each additional unit of `Comp`, `Circ`, `Elong` multiplies the odds of being a van by about 1.24, 1.54 and 2.02, respectively. `Elong` is the strongest predictor. The large drop in deviance (443.16 → 237.57) shows the model fits far better than the null model.

### 4.2 Confusion matrix (threshold = 0.5; rows = Actual, columns = Predicted)

| Actual \ Predicted | 0 | 1 |
|---|---|---|
| **0** (not van) | 115 (TN) | 11 (FP) |
| **1** (van) | 12 (FN) | 30 (TP) |

### 4.3 Evaluation metrics

| Metric | Formula | Value |
|---|---|---|
| Accuracy | (TP + TN) / n = 145 / 168 | **0.8631** |
| Sensitivity (Recall) | TP / (TP + FN) = 30 / 42 | **0.7143** |
| Specificity | TN / (TN + FP) = 115 / 126 | **0.9127** |
| Precision | TP / (TP + FP) = 30 / 41 | **0.7317** |
| F1 | 2·Precision·Sensitivity / (Precision + Sensitivity) | **0.7229** |

```r
TN <- cm3["0", "0"]; FP <- cm3["0", "1"]
FN <- cm3["1", "0"]; TP <- cm3["1", "1"]
accuracy    <- (TP + TN) / sum(cm3)
sensitivity <- TP / (TP + FN)
specificity <- TN / (TN + FP)
precision   <- TP / (TP + FP)
f1          <- 2 * precision * sensitivity / (precision + sensitivity)
```

### 4.4 Interpretation

- About 86.3% of test vehicles are classified correctly. Since 25% of the test set (42 of 168) are vans, always predicting "not van" would give 75% accuracy, so the model genuinely improves on that baseline.
- **Specificity (91.3%) is higher than sensitivity (71.4%):** the model is better at recognising non-vans than at catching every van. This is typical with an imbalanced outcome (about 25% positives) and a 0.5 threshold. If finding vans matters more, lowering the threshold (e.g. to 0.3) would raise sensitivity at the cost of more false positives.
- Of the 41 vehicles predicted as van, 73% really are vans (precision), and F1 = 0.72 shows a reasonable balance between precision and sensitivity.

---

## 5. Overall Summary and Comparison

| Model | Task | Key result |
|---|---|---|
| Multinomial (`multinom`) | 4-class vehicle type | Accuracy 51.8%; van well identified (recall 83%), opel poorly (24%) |
| Ordinal (`polr`) | `Circ_Level` (Low < Medium < High) | `Elong` and `RR` significant; `Comp` not (t = 1.64) |
| Binary (`glm`) | van vs. non-van | Accuracy 86.3%, Sensitivity 71.4%, Specificity 91.3%, F1 0.72 |

**Main takeaways:**

1. `Comp` increases the odds of van vs. bus by about 35% per unit (Exercise 1), and the odds of van vs. non-van by about 24% per unit (Exercise 3). Vans are compact, elongated shapes.
2. With the same three predictors, the binary van-vs-rest model (86%) is much more accurate than the 4-class model (52%). Separating vans from other vehicles is easy; separating opel from saab (and from bus) with these geometric features is hard.
3. Possible improvement for the multi-class problem: add more of the geometric features (e.g. `RR`) or use a non-linear classifier.
