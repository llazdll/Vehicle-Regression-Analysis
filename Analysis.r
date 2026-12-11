library(nnet)
library(MASS)
library(caret)
#=====loading csv file=====
df<-read.csv("vehicle.csv")
head(df)
dim(df)
names(df)
#====changing the file type ========
df$class      <- factor(df$class, levels = c("bus", "opel", "saab", "van"))  
df$Circ_Level <- factor(df$Circ_Level, levels = c("Low", "Medium", "High"), ordered = TRUE)
df$is_van <- as.integer(df$class == "van")
#====train test split==============
set.seed(42)
idx  <- createDataPartition(df$class, p = 0.70, list = FALSE)
train <- df[idx, ]
test  <- df[-idx, ]

table(train$class); table(test$class)
#====multinom model=======
m1 <- multinom(class ~ Comp + Circ + Elong, data = train)
summary(m1)
z <- summary(m1)$coefficients / summary(m1)$standard.errors
print(2 * (1 - pnorm(abs(z))))            
print(exp(coef(m1)))                      
print(exp(confint(m1))) 

beta_van <- coef(m1)["van", "Comp"]
OR_van   <- exp(beta_van)
beta_van; OR_van

pred1 <- predict(m1, newdata = test, type = "class")
cm1   <- table(Actual = test$class, Predicted = pred1)
cm1
acc1  <- sum(diag(cm1)) / sum(cm1); acc1
#=====polar model=======
m2 <- polr(Circ_Level ~ Comp + Elong + RR, data = train, Hess = TRUE)
summary(m2)
tv <- coef(summary(m2))[, "t value"]
print(tv)
print(abs(tv) > 1.96)                     
print(exp(coef(m2)))  
#=====glm model========
m3   <- glm(is_van ~ Comp + Circ + Elong, data = train, family = binomial)
print(summary(m3))
prob <- predict(m3, newdata = test, type = "response")
pred <- ifelse(prob >= 0.5, 1, 0)

cm3 <- table(Actual = factor(test$is_van, levels = c(0, 1)),
             Predicted = factor(pred,      levels = c(0, 1)))
print(cm3)

TN <- cm3["0", "0"]; FP <- cm3["0", "1"]
FN <- cm3["1", "0"]; TP <- cm3["1", "1"]
accuracy    <- (TP + TN) / sum(cm3)
sensitivity <- TP / (TP + FN)
specificity <- TN / (TN + FP)
precision   <- TP / (TP + FP)
f1          <- 2 * precision * sensitivity / (precision + sensitivity)
print(round(c(Accuracy = accuracy, Sensitivity = sensitivity, Specificity = specificity,
              Precision = precision, F1 = f1), 4))

