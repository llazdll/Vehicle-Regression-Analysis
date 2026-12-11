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
