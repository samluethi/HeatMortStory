#---------------------------
# Samuel Luethi // 13.11.2026 // University of Bern
# Prepare relative risk curves for all locations
# Revised: mortality from MCC, temperature from ObsData26
#---------------------------

# load libraries
library(dlnm) ; library(mixmeta) ; library(splines) ; library(tsModel)
library(mgcv) ; library(lubridate) ; library(dplyr)

#---------------------------
# LOAD & PREP DATA
#---------------------------
workdir <- "/Users/sl24f744/Documents/UniBern/Projects/Storyline/Data/"
savedir <- "/Users/sl24f744/Documents/UniBern/Projects/Storyline/Data/"
save_folder <- "RR_26/"
run_date <- 'storyline_261117'
#load(paste(workdir, "MCC_Data/MCCdata_20250307.RData", sep = ""))
load(paste(workdir, "MCC_Data/MCCdata_20230904.rdata", sep = ""))

# Select Switzerland/France/Germany
subcountry <- sort(c("sui6918", "fra0015", "ger9320"))
dlist <- dlist[cities$country%in%subcountry]
cities <- cities[cities$country%in%subcountry,]
names(dlist) <- cities$city

# load temperature data
# Expected layout: one 'date' column + one column per location.
# check.names = FALSE keeps location names as written (no "X" prefix, no "-" -> ".")
temp_dat <- read.csv(paste(workdir, "ObsData26/all_temp_DEFRCH_storyline_261113.csv", sep = ""),
                     check.names = FALSE)
temp_dat$date <- as.Date(temp_dat$date, format = "%m/%d/%y")
stopifnot(!anyNA(temp_dat$date))

# Column of 'cities' whose values match the column names in temp_dat
# (change to "cityname" if the CSV uses the long names)
temp_key <- "city"
loc_names <- as.character(cities[[temp_key]])
missing_loc <- setdiff(loc_names, names(temp_dat))
if (length(missing_loc) > 0) {
  warning("Dropping locations without observed temperature: ",
          paste(missing_loc, collapse = ", "))
  keep <- !loc_names %in% missing_loc
  dlist <- dlist[keep]
  cities <- cities[keep, ]
}
stopifnot(identical(names(dlist), cities$city))

# Replace MCC tmean with observed temperature, keep 2009-2018
# (warm-season subsetting happens AFTER the crossbasis is built, see below)
for(i in seq(length(dlist))){
  data <- dlist[[i]]
  data <- data[data$year>=2009 & data$year<=2018,]
  obs <- data.frame(date = temp_dat$date,
                    tmean_obs = temp_dat[[as.character(cities[[temp_key]][i])]])
  data <- merge(data, obs, by = "date", all.x = TRUE)
  data <- data[order(data$date),]
  data$tmean_mcc <- data$tmean      # keep the original for comparison
  data$tmean <- data$tmean_obs
  n_na <- sum(is.na(data$tmean))
  if (n_na > 0) cat(cities$city[i], ":", n_na, "days without observed temperature\n")
  dlist[[i]] <- data
}

# Select May-September only
warm_season <- seq(5,9)
for(i in seq(length(dlist))){
  data <- dlist[[i]]
  dlist[[i]] <- data[data$month %in% warm_season, ]
}

#---------------------------
# MODEL SPECIFICATION
#---------------------------
varfun <- "ns"
vardegree <- NULL
varper <- c(50, 90)

# SPECIFICATION OF THE LAG FUNCTION
lag <- 10
lagnk <- 2

# DEGREE OF FREEDOM FOR SEASONALITY
dfseas <- 4

# DEGREE OF FREEDOM FOR TREND
dftrend <- 1

# MODEL FORMULA (SUMMER FORMULA)
formula <- all ~ cb + dow + ns(doy, df = dfseas):factor(year) +
  ns(date, df = round(length(unique(year)) / dftrend / 10))

# COMPUTE PERCENTILES
per <- t(sapply(dlist,function(x)
  quantile(x$tmean,c(2.5,10,25,50,75,90,97.5)/100,na.rm=T)))

#---------------------------
# RUN THE 1ST STAGE MODEL
#---------------------------
# CREATE THE OBJECTS TO STORE THE RESULTS
ncoef <- length(varper) + ifelse(varfun=="bs",vardegree,1)
coefall <- matrix(NA, nrow(cities), ncoef, dimnames=list(cities$city))
vcovall <- vector("list", nrow(cities))
names(vcovall) <- cities$city

tmeanrange <- matrix(NA,nrow(cities),2)

for(i in seq(length(dlist))) {
  # PRINT
  if(i%%10==0){cat(i,"")}
  
  # EXTRACT THE DATA
  data <- dlist[[i]]
  # STORE RANGE TEMPERATURE
  tmeanrange[i,] <- range(data$tmean, na.rm=T)
  
  # DEFINE THE CROSSBASIS
  argvar <- list(
    fun = varfun,
    knots = quantile(data$tmean, varper / 100, na.rm = T),
    Bound = range(data$tmean, na.rm = T)
  )
  arglag <- list(knots = logknots(lag, lagnk))
  
  # group = year: lags do not run from 1-10 May back into the previous September
  cb <- crossbasis(data$tmean, lag=lag, argvar=argvar, arglag=arglag,
                   group=data$year)
  
  # RUN THE MODEL AND OBTAIN PREDICTIONS
  model <- glm(formula, data, family = quasipoisson, na.action = "na.exclude")
  
  # REDUCTION TO OVERALL CUMULATIVE
  redall <- crossreduce(cb, model, cen=mean(data$tmean,na.rm=T))
  coefall[i,] <- coef(redall)
  vcovall[[i]] <- vcov(redall)
}


#---------------------------
# RUN SECOND STAGE MODEL
#---------------------------
avgtmean <- sapply(dlist, function(x) mean(x$tmean, na.rm = T))
rangetmean <- sapply(dlist, function(x) IQR(x$tmean, na.rm = T))

# RUN META-REGRESSION MODEL (with mixmeta package)
mvmlall <- mixmeta(coefall ~ avgtmean + rangetmean, vcovall, data=cities,
                   control = list(showiter = T, igls.inititer = 10), method = "reml")
summary(mvmlall)
# OBTAIN BLUPS
blupall <- blup(mvmlall, vcov = T)


#---------------------------
# ESTIMATES & EXPORTS
#---------------------------

# ESTIMATE THE MMT
# DEFINE MINIMUM MORTALITY VALUES
mmt_range <- 2:98   # percentiles searched for the MMT
minperccity <- maxtemp_per <- mintempcity <- rep(NA,length(dlist))
names(mintempcity) <- names(minperccity) <- cities$city

for(i in seq(length(dlist))) {
  if(i%%10==0){cat(i,"")}
  # EXTRACT THE DATA
  data <- dlist[[i]]
  predvar <- quantile(data$tmean, mmt_range/100, na.rm=T)
  # REDEFINE THE FUNCTION USING ALL THE ARGUMENTS (BOUNDARY KNOTS INCLUDED)
  argvar <- list(x=predvar,fun=varfun,
                 knots = quantile(data$tmean, varper / 100, na.rm = T),
                 Bound=range(data$tmean,na.rm=T))
  if(!is.null(vardegree)) argvar$degree <- vardegree
  bvar <- do.call(onebasis,argvar)
  # which.min returns a position (1 = 2nd percentile), map it back to the percentile
  minperccity[i] <- mmt_range[which.min(bvar %*% blupall[[i]]$blup)]
  mintempcity[i] <- quantile(data$tmean,minperccity[i]/100,na.rm=T)
  maxtemp_per[i] <- max(data$tmean, na.rm=T)
}

cities$mmt <- mintempcity


#---------------------------
# SAVE RR AND TEMPERATURE-MORTALITY DATA TO CSV FOR TRANSFER TO PYTHON
#---------------------------

# Common temperature grid, wide enough for the +8 degC extrapolation
ex_add <- 8
tmin_all <- min(sapply(dlist, function(x) min(x$tmean, na.rm=T)))
tmax_all <- max(sapply(dlist, function(x) max(x$tmean, na.rm=T)))
temp_grid <- round(seq(floor(tmin_all), ceiling(tmax_all) + ex_add, 0.1), 1)
grid_key <- sprintf("%.1f", temp_grid)

empty <- data.frame(temp = temp_grid,
                    matrix(NA_real_, nrow = length(temp_grid), ncol = nrow(cities),
                           dimnames = list(NULL, cities$cityname)),
                    check.names = FALSE)
RRfit <- RRlow <- RRhigh <- empty
RREXfit <- RREXlow <- RREXhigh <- empty

for(i in seq(length(dlist))) {
  if(i%%50==0){cat(i,"")}
  data <- dlist[[i]]
  col <- i + 1   # column 1 is 'temp'
  temp_per <- round(seq(round(min(data$tmean, na.rm=T),1),
                        round(max(data$tmean, na.rm=T),1), 0.1), 1)
  temp_per_ex <- round(seq(round(min(data$tmean, na.rm=T),1),
                           round(max(data$tmean, na.rm=T),1) + ex_add, 0.1), 1)
  
  argvar <- list(x=data$tmean,fun=varfun,
                 knots=quantile(data$tmean, varper / 100, na.rm = T),
                 Bound=range(data$tmean,na.rm=T))
  if(!is.null(vardegree)) argvar$degree <- vardegree
  bvar <- do.call(onebasis,argvar)
  
  # observed range
  pred2 <- crosspred(bvar,coef=blupall[[i]]$blup,vcov=blupall[[i]]$vcov,
                     model.link="log",cen=mintempcity[i], at=temp_per)
  idx <- match(sprintf("%.1f", pred2$predvar), grid_key)
  RRfit[idx, col]  <- pred2$allRRfit
  RRlow[idx, col]  <- pred2$allRRlow
  RRhigh[idx, col] <- pred2$allRRhigh
  
  # extrapolation
  pred_ex <- crosspred(bvar,coef=blupall[[i]]$blup,vcov=blupall[[i]]$vcov,
                       model.link="log",cen=mintempcity[i], at=temp_per_ex)
  idx <- match(sprintf("%.1f", pred_ex$predvar), grid_key)
  RREXfit[idx, col]  <- pred_ex$allRRfit
  RREXlow[idx, col]  <- pred_ex$allRRlow
  RREXhigh[idx, col] <- pred_ex$allRRhigh
}

dir.create(paste0(savedir, save_folder), recursive = TRUE, showWarnings = FALSE)
write.csv(RRfit, paste(savedir, save_folder, 'RRfit_', run_date,".csv", sep=""))
write.csv(RRlow, paste(savedir, save_folder, 'RRlow_', run_date,".csv", sep=""))
write.csv(RRhigh, paste(savedir, save_folder, 'RRhigh_', run_date,".csv", sep=""))

write.csv(RREXfit, paste(savedir, save_folder, 'RREXfit_', run_date,".csv", sep=""))
write.csv(RREXlow, paste(savedir, save_folder, 'RREXlow_', run_date,".csv", sep=""))
write.csv(RREXhigh, paste(savedir, save_folder, 'RREXhigh_', run_date,".csv", sep=""))

city <- names(mintempcity)
TMM <- unname(mintempcity)
data_tmm <- data.frame(city, TMM)
write.csv(data_tmm, paste(savedir, save_folder, 'TMM_', run_date,".csv", sep=""))
write.csv(cities, paste(savedir, save_folder, 'cities_', run_date,".csv", sep=""))




#---------------------------
# PDF WITH RR CURVES OF ALL LOCATIONS (12 panels per A4 landscape page)
#---------------------------
col_line <- "#2a78d6"   # curve
col_ref  <- "#52514e"   # RR = 1 and MMT reference lines
per_page <- 12

pdf(paste0(savedir, save_folder, "RRcurves_", run_date, ".pdf"),
    width = 11.7, height = 8.3)
par(mfrow = c(3, 4), mar = c(3.2, 3.4, 1.8, 0.6), oma = c(1.8, 0, 0, 0),
    mgp = c(2.1, 0.5, 0), las = 1, bty = "l", tcl = -0.25,
    cex.axis = 0.8, cex.lab = 0.85, cex.main = 0.95, font.main = 1)

t <- RREXfit$temp
for (i in seq_len(nrow(cities))) {
  col   <- i + 1                        # column 1 is 'temp'
  ok    <- !is.na(RRfit[[col]])         # observed temperature range
  ok_ex <- !is.na(RREXfit[[col]])       # observed range + extrapolation
  
  ylim <- c(min(0.8, RRlow[[col]][ok]),
            max(RREXfit[[col]][ok_ex], RRhigh[[col]][ok]))
  plot(NA, xlim = range(t[ok_ex]), ylim = ylim,
       xlab = "Temperature (°C)", ylab = "RR", main = cities$cityname[i])
  
  # 95% CI: lighter over the extrapolated range, stronger over the observed range
  polygon(c(t[ok_ex], rev(t[ok_ex])),
          c(RREXlow[[col]][ok_ex], rev(RREXhigh[[col]][ok_ex])),
          col = adjustcolor(col_line, 0.10), border = NA)
  polygon(c(t[ok], rev(t[ok])),
          c(RRlow[[col]][ok], rev(RRhigh[[col]][ok])),
          col = adjustcolor(col_line, 0.25), border = NA)
  
  abline(h = 1, col = col_ref, lwd = 0.8)
  abline(v = mintempcity[i], col = col_ref, lwd = 0.8, lty = 3)
  lines(t[ok_ex], RREXfit[[col]][ok_ex], col = col_line, lwd = 1.5, lty = 2)
  lines(t[ok], RRfit[[col]][ok], col = col_line, lwd = 2)
  
  # key once per page
  if ((i - 1) %% per_page == 0) {
    mtext(paste("Solid: observed temperature range  |  dashed: +", ex_add,
                " °C extrapolation  |  dotted: MMT  |  bands: 95% CI", sep = ""),
          side = 1, outer = TRUE, line = 0.6, cex = 0.75, col = col_ref)
  }
}
dev.off()

# Reload MCC into its own environment so dlist/cities above are not overwritten
mcc <- new.env()
load(paste(workdir, "MCC_Data/MCCdata_20250307.RData", sep = ""), envir = mcc)
sel <- match(cities$city, mcc$cities$city)   # same locations as the RR curves
stopifnot(!anyNA(sel))

to_wide <- function(var) {
  cols <- lapply(seq_along(sel), function(k) {
    d <- mcc$dlist[[sel[k]]][c("date", var)]
    names(d)[2] <- cities$city[k]
    d
  })
  Reduce(function(a, b) merge(a, b, by = "date", all = TRUE), cols)
}

all_mort <- to_wide("all")     # full MCC period, all months
all_temp <- to_wide("tmean")   # MCC tmean (observed temps are in ObsData26)

write.csv(all_mort, paste(savedir, save_folder, 'all_mort_DEFRCH_', run_date, ".csv", sep=""))
write.csv(all_temp, paste(savedir, save_folder, 'all_temp_MCC_DEFRCH_', run_date, ".csv", sep=""))