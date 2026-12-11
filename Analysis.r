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
