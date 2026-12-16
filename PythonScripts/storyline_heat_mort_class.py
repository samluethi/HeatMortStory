"""
Author: Samuel Lüthi
Contact: samuel.luethi@usys.ethz.ch
Creation data: 03.05.2023
"""

__all__ = ['HeatMort']

import logging
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import genextreme as gev
from bias_correction import *
from storyline_plots import StorylinePlots

class HeatMort(StorylinePlots):

    def __init__(self,
                 obs_series=None,
                 obs_series_bc=None,
                 obs_series_full=None,
                 large_ensemble=None,
                 large_ensemble_bc=None,
                 boosts=None,
                 hindcast_subseasonal=None,
                 hindcast_seasonal=None,
                 mortality=None,
                 rr=None,
                 mmt=None):

        self.obs_series = obs_series
        self.obs_series_bc = obs_series_bc
        self.obs_series_full = obs_series_full
        self.large_ensemble = large_ensemble
        self.large_ensemble_bc = large_ensemble_bc
        self.boosts = boosts
        self.hindcast_subseasonal = hindcast_subseasonal
        self.hindcast_seasonal = hindcast_seasonal
        self.mortality = mortality
        self.rr = rr
        self.mmt = mmt

        # load plot functions
        super().__init__()

    def calc_attrib_deaths(self, kind='obs', bias_correction=True,
                           start_day_temp=None, end_day_temp=None,
                            start_day_mort=None, end_day_mort=None,
                            bc_minq=0.01, bc_maxq=0.99, bc_incq=0.01):
    
        """ Calculates attributubal deaths to temperature and heat.

        Parameters
        ----------
        ens : np.array
            array containing temperature data
        mort_doy : np.array
            daily mortality data [n_years, 365]
        IF_RR : np.array
            relative risk of mortality
        IF_temp : np.array
            temperature axis corresponding to IF_RR
        TMM : float
            temperature of minimum mortality

        Returns
        -------
        atrib_deaths_temp : np.array
            daily temperature related deaths
        atrib_deaths_heat : np.array
            daily heat related deaths

        """
        
        # get temperature data & prepare mortality data
        if kind == 'obs':
            temp = self._prep_temperature_obs(start_day_temp, end_day_temp)
            mort_doy = self._prep_mortality_obs(start_day_temp, end_day_temp) # dates need to be aligned
            mort_ma = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_ma).rolling(window=10, center=False).mean().shift(-9)
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))

        if kind == 'obs_cf':
            temp = self._prep_temperature_obs_full(start_day_temp, end_day_temp)
            mort_doy = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_doy).rolling(window=10, center=False).mean().shift(-9)
            mort_doy = np.transpose(np.tile(mort_doy, (temp.shape[1], 1)))
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))

        elif kind == 'smile':
            temp = self._prep_temperature_smile(bias_correction, bc_minq, bc_maxq, bc_incq)
            mort_doy = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_doy).rolling(window=10, center=False).mean().shift(-9)
            mort_doy = np.transpose(np.tile(mort_doy, (temp.shape[1], 1)))
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))

        elif kind == 'boosts':
            temp = self._prep_temperature_boosts(bias_correction, bc_minq, bc_maxq, bc_incq)
            mort_doy = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_doy).rolling(window=10, center=False).mean().shift(-9)
            mort_doy = np.transpose(np.tile(mort_doy, (temp.shape[1], 1)))
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))

        elif kind == 'hindcast_subseasonal':
            temp = self._prep_temperature_hindcast(kind=kind)
            mort_doy = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_doy).rolling(window=10, center=False).mean().shift(-9)
            mort_doy = np.transpose(np.tile(mort_doy, (temp.shape[1], 1)))
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))

        elif kind == 'hindcast_seasonal':
            temp = self._prep_temperature_hindcast(kind=kind)
            mort_doy = self._prep_mean_daily_deaths(start_day_mort, end_day_mort)
            mort_ma = pd.Series(mort_doy).rolling(window=10, center=False).mean().shift(-9)
            mort_doy = np.transpose(np.tile(mort_doy, (temp.shape[1], 1)))
            mort_ma = np.transpose(np.tile(mort_ma, (temp.shape[1], 1)))
        
        # mean summer mortality from May 1 to September 30
        may1 = 121
        sep30 = 273
        an_mort = np.nansum(mort_ma[may1:sep30, 0])

        # store moving average of mortality
        self.mort_ma = mort_ma[:,0]

        # remove temperature values below MMT
        MMT = self.rr.temp.values[np.argmin(self.rr.RRfit)]
        temp[temp<MMT] = np.nan
        
        # get relative risk of mortality given temperature
        # (AF = (RR - 1) / RR)
        attrib_frac_simple = (np.interp(temp, self.rr.temp, self.rr.RRfit) - 1) / np.interp(temp, self.rr.temp, self.rr.RRfit)
        attrib_frac_simple_high = (np.interp(temp, self.rr.temp, self.rr.RRhigh) - 1) / np.interp(temp, self.rr.temp, self.rr.RRhigh)
        attrib_frac_simple_low = (np.interp(temp, self.rr.temp, self.rr.RRlow) - 1) / np.interp(temp, self.rr.temp, self.rr.RRlow)

        # calculate attributable deaths
        daily_heat_deaths = attrib_frac_simple * mort_ma
        daily_heat_deaths_high = attrib_frac_simple_high * mort_ma
        daily_heat_deaths_low = attrib_frac_simple_low * mort_ma

        # full function including lagged exposure
        # (AF = (((RR - 1) / RR) * moving_average(mortality)) / annual_mortality)
        attrib_frac = (attrib_frac_simple * mort_ma) / an_mort
        attrib_frac_high = (attrib_frac_simple_high * mort_ma) / an_mort
        attrib_frac_low = (attrib_frac_simple_low * mort_ma) / an_mort
        
        # store results
        if kind == 'obs':
            self.daily_obs_deaths = daily_heat_deaths
            self.daily_obs_deaths_high = daily_heat_deaths_high
            self.daily_obs_deaths_low = daily_heat_deaths_low
            self.daily_obs_af = attrib_frac
            self.daily_obs_af_high = attrib_frac_high
            self.daily_obs_af_low = attrib_frac_low
            self.daily_obs_af_adjusted = attrib_frac_simple
            self.daily_obs_af_adjusted_high = attrib_frac_simple_high
            self.daily_obs_af_adjusted_low = attrib_frac_simple_low
        elif kind == 'obs_cf':
            self.daily_obs_cf_deaths = daily_heat_deaths
            self.daily_obs_cf_deaths_high = daily_heat_deaths_high
            self.daily_obs_cf_deaths_low = daily_heat_deaths_low
            self.daily_obs_cf_af = attrib_frac
            self.daily_obs_cf_af_high = attrib_frac_high
            self.daily_obs_cf_af_low = attrib_frac_low
            self.daily_obs_cf_af_adjusted = attrib_frac_simple
            self.daily_obs_cf_af_adjusted_high = attrib_frac_simple_high
            self.daily_obs_cf_af_adjusted_low = attrib_frac_simple_low
        elif kind == 'smile':
            self.daily_smile_deaths = daily_heat_deaths
            self.daily_smile_deaths_high = daily_heat_deaths_high
            self.daily_smile_deaths_low = daily_heat_deaths_low
            self.daily_smile_af = attrib_frac
            self.daily_smile_af_high = attrib_frac_high
            self.daily_smile_af_low = attrib_frac_low
            self.daily_smile_af_adjusted = attrib_frac_simple
            self.daily_smile_af_adjusted_high = attrib_frac_simple_high
            self.daily_smile_af_adjusted_low = attrib_frac_simple_low
        elif kind == 'boosts':
            self.daily_boosts_deaths = daily_heat_deaths
            self.daily_boosts_deaths_high = daily_heat_deaths_high
            self.daily_boosts_deaths_low = daily_heat_deaths_low
            self.daily_boosts_af = attrib_frac
            self.daily_boosts_af_high = attrib_frac_high
            self.daily_boosts_af_low = attrib_frac_low
            self.daily_boosts_af_adjusted = attrib_frac_simple
            self.daily_boosts_af_adjusted_high = attrib_frac_simple_high
            self.daily_boosts_af_adjusted_low = attrib_frac_simple_low
        elif kind == 'hindcast_subseasonal':
            self.daily_hindcast_subs_deaths = daily_heat_deaths
            self.daily_hindcast_subs_deaths_high = daily_heat_deaths_high
            self.daily_hindcast_subs_deaths_low = daily_heat_deaths_low
            self.daily_hindcast_subs_af = attrib_frac
            self.daily_hindcast_subs_af_high = attrib_frac_high
            self.daily_hindcast_subs_af_low = attrib_frac_low
            self.daily_hindcast_subs_af_adjusted = attrib_frac_simple
            self.daily_hindcast_subs_af_adjusted_high = attrib_frac_simple_high
            self.daily_hindcast_subs_af_adjusted_low = attrib_frac_simple_low
        elif kind == 'hindcast_seasonal':
            self.daily_hindcast_seas_deaths = daily_heat_deaths
            self.daily_hindcast_seas_deaths_high = daily_heat_deaths_high
            self.daily_hindcast_seas_deaths_low = daily_heat_deaths_low
            self.daily_hindcast_seas_af = attrib_frac
            self.daily_hindcast_seas_af_high = attrib_frac_high
            self.daily_hindcast_seas_af_low = attrib_frac_low
            self.daily_hindcast_seas_af_adjusted = attrib_frac_simple
            self.daily_hindcast_seas_af_adjusted_high = attrib_frac_simple_high
            self.daily_hindcast_seas_af_adjusted_low = attrib_frac_simple_low
      

    def _prep_mean_daily_deaths(self, start_day=None, end_day=None):
        """Calculate mean daily deaths for given years."""
        # make sure date is datetime & contains no leap days
        mort = self.mortality.copy()
        mort['date'] = pd.to_datetime(mort['date'])
        assert mort.date.dtype == 'datetime64[ns]'
        mort = mort[~((mort.date.dt.month == 2) & (mort.date.dt.day == 29))]

        # see if start_day and end_day are given
        if start_day is not None and end_day is not None:
            # make pandas datetime from start_day and end_day
            start_day = pd.to_datetime(start_day, format='%Y-%m-%d')
            end_day = pd.to_datetime(end_day, format='%Y-%m-%d')
            # slice date as defined
            mort = mort[(mort.date >= start_day) & (mort.date <= end_day)]

        n_years = int(len(mort.date.dt.year.unique()))
        # set date as index
        mort.set_index('date', inplace=True)
        mort_doy = np.reshape(mort.iloc[:,0].values, (n_years, 365))
        mort_doy_mean = np.mean(mort_doy, 0)
        # make seven day rolling mean including end of year and beginning of year
        mort_doy_mean = pd.Series(mort_doy_mean).rolling(window=7,
                            center=True, min_periods=1).mean().values

        return mort_doy_mean

    def _prep_mortality_obs(self, start_day=None, end_day=None):

        mort = self.mortality.copy()
        mort['date'] = pd.to_datetime(mort['date'])
        assert mort.date.dtype == 'datetime64[ns]'
        mort = mort[~((mort.date.dt.month == 2) & (mort.date.dt.day == 29))]

        # see if start_day and end_day are given
        if start_day is not None and end_day is not None:
            # make pandas datetime from start_day and end_day
            start_day = pd.to_datetime(start_day, format='%Y-%m-%d')
            end_day = pd.to_datetime(end_day, format='%Y-%m-%d')
            # slice date as defined
            mort = mort[(mort.date >= start_day) & (mort.date <= end_day)]

        n_years = int(len(mort.date.dt.year.unique()))
        # set date as index
        mort.set_index('date', inplace=True)
        # array of shape (n_years, 365)
        mort_doy = np.reshape(mort.iloc[:,0].values, (n_years, 365)).T

        return mort_doy

    def _prep_temperature_boosts(self, bias_correction=True,
                                 minq=0.01, maxq=0.99, incq=0.01):
        """Prepares temperature np.array for boosts."""

        if bias_correction:
            bc_boost = bias_correct_ensemble(self.large_ensemble_bc,
                                             self.obs_series_bc.iloc[:,0],
                                             self.boosts,
                                             minq, maxq, incq)
            bc_boost.index = self.boosts.index
        else:
            bc_boost = self.boosts

        # check if bc_boost.index.year.values[0] gives an attribute error
        if hasattr(bc_boost.index, 'year'):
            year = bc_boost.index.year.values[0]
            if len(bc_boost.index.year.unique()) > 1:
                bc_boost.index = bc_boost.index.map(lambda x: x.replace(year=year))
        else:
            year = 2039 # dummy year as quick fix only
            days = np.array(bc_boost.index)
            fictional_data = pd.to_datetime([d-1 for d in days], unit='D', origin=pd.Timestamp('01-01-'+str(year)))
            bc_boost.index = fictional_data

        start = pd.to_datetime(str(year)+'-01-01')
        end = pd.to_datetime(str(year)+'-12-31')
        dates = pd.date_range(start, end)
        # if year is leap year, remove leap day
        dates = dates[~((dates.month == 2) & (dates.day == 29))]
        # make pandas frame with dates as index and boosts as columns
        boosts365 = pd.DataFrame(index=dates)
        boosts365 = boosts365.join(bc_boost)

        # update self.boosts
        self.boosts365 = boosts365.copy()

        return boosts365.to_numpy()

    def _prep_temperature_obs(self, start_day=None, end_day=None):
        obs = self.obs_series.copy()
        # make date index to date column
        obs['date'] = pd.to_datetime(obs.index)
        # remove leap days
        obs = obs[~((obs.date.dt.month == 2) & (obs.date.dt.day == 29))]

        # see if start_day and end_day are given
        if start_day is not None and end_day is not None:
            # make pandas datetime from start_day and end_day
            start_day = pd.to_datetime(start_day, format='%Y-%m-%d')
            end_day = pd.to_datetime(end_day, format='%Y-%m-%d')
            # slice date as defined
            obs = obs[(obs.date >= start_day) & (obs.date <= end_day)]

        n_years = int(len(obs.date.dt.year.unique()))
        # set date as index
        obs.set_index('date', inplace=True)

        # update self.obs_series
        self.obs365 = obs.copy()

        # array of shape (n_years, 365)
        obs_doy = np.reshape(obs.iloc[:,0].values, (n_years, 365)).T

        return obs_doy
    
    def _prep_temperature_obs_full(self, start_day=None, end_day=None):
        obs = self.obs_series_full.copy()
        # make date index to date column
        obs['date'] = pd.to_datetime(obs.index)
        # remove leap days
        obs = obs[~((obs.date.dt.month == 2) & (obs.date.dt.day == 29))]

        # see if start_day and end_day are given
        if start_day is not None and end_day is not None:
            # make pandas datetime from start_day and end_day
            start_day = pd.to_datetime(start_day, format='%Y-%m-%d')
            end_day = pd.to_datetime(end_day, format='%Y-%m-%d')
            # slice date as defined
            obs = obs[(obs.date >= start_day) & (obs.date <= end_day)]

        n_years = int(len(obs.date.dt.year.unique()))
        # set date as index
        obs.set_index('date', inplace=True)

        # update self.obs_series
        self.obsfull365 = obs.copy()

        # array of shape (n_years, 365)
        obs_doy = np.reshape(obs.iloc[:,0].values, (n_years, 365)).T

        return obs_doy
    
    def _prep_temperature_smile(self, bias_correction=True,
                                minq=0.01, maxq=0.99, incq=0.01):
        """Prepares temperature np.array for smile."""

        if bias_correction:
            bc_smile = bias_correct_ensemble(self.large_ensemble_bc,
                                            self.obs_series_bc.iloc[:,0],
                                            self.large_ensemble,
                                            minq, maxq, incq)
            bc_smile.index = self.large_ensemble.index
        else:
            bc_smile = self.large_ensemble

        # reformate smile data to 365 days * [n_years * n_members]
        bc_smile = bc_smile.melt(ignore_index=False)
        # extract year, month and day from date index
        bc_smile['year'] = bc_smile.index.year
        bc_smile['month'] = bc_smile.index.month
        bc_smile['day'] = bc_smile.index.day

        # combine variables and year to new column
        bc_smile['var_year'] = bc_smile.variable + '_' + bc_smile.year.astype(str)
        bc_smile['month_day'] = bc_smile.month.astype(str).str.zfill(2) + '-' + bc_smile.day.astype(str).str.zfill(2)
        bc_smile.drop(columns=['year', 'month', 'day', 'variable'], inplace=True)
        bc_smile.set_index('month_day', inplace=True)
        # pivot to wide format, ignore index
        bc_smile = bc_smile.pivot(columns='var_year', values='value')
        self.smile365 = bc_smile.copy()

        return bc_smile.to_numpy()
    
    def _prep_temperature_hindcast(self, kind='subseasonal'):
        """ Bias correction is more complex for hindcasts and is thus
        done in a preprocessing step. """

        if kind == 'hindcast_subseasonal':
            self.hindcast365_subs = self.hindcast_subseasonal.copy()
            return self.hindcast_subseasonal.to_numpy()
        elif kind == 'hindcast_seasonal':
            self.hindcast365_seas = self.hindcast_seasonal.copy()
            return self.hindcast_seasonal.to_numpy()
    
    def get_block_max_window(self, kind='obs', var='mort', target_var='abs', window=10, blocksize=0):
        """Aggregates data to a moving window of length window."""
        
        if blocksize == 0:
            if var == 'mort':
                dat, dat_high, dat_low = self.dat_for_blockmax(kind=kind, var=var, target_var=target_var, window=window)
            elif var == 'degree_days' or var == 'temperature':
                dat = self.dat_for_blockmax(kind=kind, var=var, target_var=target_var, window=window)
        else:
            dat = self.blockdat_for_blockmax(
                    kind=kind, var=var, target_var=target_var,
                    window=window, blocksize=blocksize)

        if var == 'mort' or var == 'degree_days':
            dat.fillna(0, inplace=True)
            if target_var == 'abs':
                blockmax_window = dat.rolling(window=window).sum().max()
            elif target_var == 'af':
                blockmax_window = dat.rolling(window=window).mean().max()
        elif var == 'temperature':
            blockmax_window = dat.rolling(window=window).mean().max()
            blockmax_window = blockmax_window.dropna()

        if var == 'mort' and blocksize == 0:
            if target_var == 'abs':
                dat_high.fillna(0, inplace=True)
                dat_low.fillna(0, inplace=True)
                blockmax_window_high = dat_high.rolling(window=window).sum().max()
                blockmax_window_low = dat_low.rolling(window=window).sum().max()
            elif target_var == 'af':
                dat_high.fillna(0, inplace=True)
                dat_low.fillna(0, inplace=True)
                blockmax_window_high = dat_high.rolling(window=window).mean().max()
                blockmax_window_low = dat_low.rolling(window=window).mean().max()
        
        if var == 'mort' and blocksize == 0:
            return blockmax_window, blockmax_window_high, blockmax_window_low
        elif var == 'mort' or var == 'degree_days' or var == 'temperature':
            return blockmax_window
        
    def dat_for_blockmax(self, kind='obs', var='mort', target_var='abs', window=10):
        """Get data for blockmax calculation for case of blocksize equal 0"""

        if var == 'mort':
            if kind == 'obs':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_obs_deaths)
                    dat_high = pd.DataFrame(self.daily_obs_deaths_high)
                    dat_low = pd.DataFrame(self.daily_obs_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_obs_af)
                    dat_high = pd.DataFrame(self.daily_obs_af_high)
                    dat_low = pd.DataFrame(self.daily_obs_af_low)
            if kind == 'obs_cf':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_obs_cf_deaths)
                    dat_high = pd.DataFrame(self.daily_obs_cf_deaths_high)
                    dat_low = pd.DataFrame(self.daily_obs_cf_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_obs_cf_af)
                    dat_high = pd.DataFrame(self.daily_obs_cf_af_high)
                    dat_low = pd.DataFrame(self.daily_obs_cf_af_low)
            elif kind == 'smile':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_smile_deaths)
                    dat_high = pd.DataFrame(self.daily_smile_deaths_high)
                    dat_low = pd.DataFrame(self.daily_smile_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_smile_af)
                    dat_high = pd.DataFrame(self.daily_smile_af_high)
                    dat_low = pd.DataFrame(self.daily_smile_af_low)
            elif kind == 'boosts':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_boosts_deaths)
                    dat_high = pd.DataFrame(self.daily_boosts_deaths_high)
                    dat_low = pd.DataFrame(self.daily_boosts_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_boosts_af)
                    dat_high = pd.DataFrame(self.daily_boosts_af_high)
                    dat_low = pd.DataFrame(self.daily_boosts_af_low)
            elif kind == 'hindcast_subseasonal':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_hindcast_subs_deaths)
                    dat_high = pd.DataFrame(self.daily_hindcast_subs_deaths_high)
                    dat_low = pd.DataFrame(self.daily_hindcast_subs_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_hindcast_subs_af)
                    dat_high = pd.DataFrame(self.daily_hindcast_subs_af_high)
                    dat_low = pd.DataFrame(self.daily_hindcast_subs_af_low)
            elif kind == 'hindcast_seasonal':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_hindcast_seas_deaths)
                    dat_high = pd.DataFrame(self.daily_hindcast_seas_deaths_high)
                    dat_low = pd.DataFrame(self.daily_hindcast_seas_deaths_low)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_hindcast_seas_af)
                    dat_high = pd.DataFrame(self.daily_hindcast_seas_af_high)
                    dat_low = pd.DataFrame(self.daily_hindcast_seas_af_low)
        elif var == 'degree_days':
            if kind == 'obs':
                dat = pd.DataFrame(self.heat_degree_days_obs)
                dat = pd.DataFrame(np.reshape(dat.iloc[:,0].values, (-1, 365)).T)
            elif kind == 'obs_cf':
                dat = pd.DataFrame(self.heat_degree_days_obs_cf)
                dat = pd.DataFrame(np.reshape(dat.iloc[:,0].values, (-1, 365)).T)
            elif kind == 'smile':
                dat = pd.DataFrame(self.heat_degree_days_smile)
            elif kind == 'boosts':
                dat = pd.DataFrame(self.heat_degree_days_boosts)
            elif kind == 'hindcast_subseasonal':
                dat = pd.DataFrame(self.heat_degree_days_hindcast_subs)
            elif kind == 'hindcast_seasonal':
                dat = pd.DataFrame(self.heat_degree_days_hindcast_seas)
        elif var == 'temperature':
            if kind == 'obs':
                dat = pd.DataFrame(self.obs365)
                dat = pd.DataFrame(np.reshape(dat.iloc[:,0].values, (-1, 365)).T)
            elif kind == 'obs_cf':
                dat = pd.DataFrame(self.obsfull365)
                dat = pd.DataFrame(np.reshape(dat.iloc[:,0].values, (-1, 365)).T)
            elif kind == 'smile':
                dat = pd.DataFrame(self.smile365)
            elif kind == 'boosts':
                dat = pd.DataFrame(self.boosts365)
            elif kind == 'hindcast_subseasonal':
                dat = pd.DataFrame(self.hindcast365_subs)
            elif kind == 'hindcast_seasonal':
                dat = pd.DataFrame(self.hindcast365_seas)
        
        if var == 'mort':
            return dat, dat_high, dat_low
        elif var == 'degree_days' or 'temperature':
            return dat
        
  
    def get_date_max_obs(self, window=10, n_max=1, var='mort', target_var='abs'):
        """Get date of maximum attributable deaths in observation data.
        
        Parameters
        ----------
        window : int
            length of moving window in days
        n_max : int
            n^th biggest period to be returned
            """

        # get sum of moving window days
        if var == 'mort':
            if target_var == 'abs':
                dat = pd.DataFrame(self.daily_obs_deaths)
            elif target_var == 'af':
                dat = pd.DataFrame(self.daily_obs_af)
        elif var == 'temperature':
            dat = pd.DataFrame(self.obs365)
            dat = pd.DataFrame(np.reshape(dat.iloc[:,0].values, (-1, 365)).T)
        dat.fillna(0, inplace=True)
        blockmax_window = dat.rolling(window=window).sum()
        blockmax_window.fillna(0, inplace=True)

        # get index of max value
        bm_np = blockmax_window.to_numpy()

        for i in range(n_max):
            # get index of max value
            ind_day, ind_year = np.where(bm_np == bm_np.max())
            # get date of max value
            date_start = self.obs365.index[ind_year*365+ind_day-window+2]
            date_end = self.obs365.index[ind_year*365+ind_day+1]

            if n_max == i+1: # return date
                return date_start, date_end
            else: # set current max year to 0 to find next period
                bm_np[:, ind_year] = 0
            
    def get_date_max_boosts(self, window=10, n_max=1, var='mort', target_var='abs'):
        """Get date of maximum attributable deaths in boosted data.
        
        Parameters
        ----------
        window : int
            length of moving window in days
        n_max : int
            n^th biggest period to be returned
            """

        # get sum of moving window days
        if var == 'mort':
            if target_var == 'abs':
                dat = pd.DataFrame(self.daily_boosts_deaths)
            elif target_var == 'af':
                dat = pd.DataFrame(self.daily_boosts_af)
        elif var == 'temperature':
            dat = pd.DataFrame(self.boosts365)
                
        dat.fillna(0, inplace=True)
        blockmax_window = dat.rolling(window=window).sum()
        blockmax_window.fillna(0, inplace=True)

        # get index of max value
        bm_np = blockmax_window.to_numpy()

        for i in range(n_max):
            # get index of max value
            ind_day, ind_member = np.where(bm_np == bm_np.max())
            # get date of max value
            date_start = self.boosts365.index[ind_day-window+1]
            date_end = self.boosts365.index[ind_day]
            member = self.boosts365.columns[ind_member]

            if n_max == i+1: # return data and member
                return date_start, date_end, member
            else: # set current max year to 0 to find next period
                bm_np[:, ind_member] = 0

    def get_date_max_hindcast(self, kind='hindcast_subseasonal', window=10, n_max=1, var='mort', target_var='abs'):
        """Get date of maximum attributable deaths in boosted data.
        
        Parameters
        ----------
        window : int
            length of moving window in days
        n_max : int
            n^th biggest period to be returned
            """

        # get sum of moving window days
        if var == 'mort':
            if kind == 'hindcast_subseasonal':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_hindcast_subs_deaths)
                    dat365 = pd.DataFrame(self.hindcast_subseasonal)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_hindcast_subs_af)
                    dat365 = pd.DataFrame(self.hindcast_subseasonal)
            elif kind == 'hindcast_seasonal':
                if target_var == 'abs':
                    dat = pd.DataFrame(self.daily_hindcast_seas_deaths)
                    dat365 = pd.DataFrame(self.hindcast_seasonal)
                elif target_var == 'af':
                    dat = pd.DataFrame(self.daily_hindcast_seas_af)
                    dat365 = pd.DataFrame(self.hindcast_seasonal)
        elif var == 'temperature':
            if kind == 'hindcast_subseasonal':
                dat = pd.DataFrame(self.hindcast365_subs)
                dat365 = pd.DataFrame(self.hindcast_subseasonal)
            elif kind == 'hindcast_seasonal':
                dat = pd.DataFrame(self.hindcast365_seas)
                dat365 = pd.DataFrame(self.hindcast_seasonal)
                
        dat.fillna(0, inplace=True)
        blockmax_window = dat.rolling(window=window).sum()
        blockmax_window.fillna(0, inplace=True)

        # get index of max value
        bm_np = blockmax_window.to_numpy()

        for i in range(n_max):
            # get index of max value
            ind_day, ind_member = np.where(bm_np == bm_np.max())
            # get date of max value
            date_start = dat365.index[ind_day-window+1]
            date_end = dat365.index[ind_day]
            member = dat365.columns[ind_member]

            if n_max == i+1: # return data and member
                return date_start, date_end, member
            else: # set current max year to 0 to find next period
                bm_np[:, ind_member] = 0

    def get_date_max_smile(self, window=10, n_max=1, var='mort', target_var='abs'):
        """Get date of maximum attributable deaths in smile data.
        
        Parameters
        ----------
        window : int
            length of moving window in days
        n_max : int
            n^th biggest period to be returned
            """

        # get sum of moving window days
        if var == 'mort':
            if target_var == 'abs':
                dat = pd.DataFrame(self.daily_smile_deaths)
            elif target_var == 'af':
                dat = pd.DataFrame(self.daily_smile_af)
        elif var == 'temperature':
            dat = pd.DataFrame(self.smile365)
                
        dat.fillna(0, inplace=True)
        blockmax_window = dat.rolling(window=window).sum()
        blockmax_window.fillna(0, inplace=True)

        # get index of max value
        bm_np = blockmax_window.to_numpy()

        for i in range(n_max):
            # get index of max value
            ind_day, ind_member = np.where(bm_np == bm_np.max())
            # get date of max value
            date_start = self.smile365.index[ind_day-window+1]
            date_end = self.smile365.index[ind_day]
            member = self.smile365.columns[ind_member]

            if n_max == i+1: # return data and member
                return date_start, date_end, member
            else: # set current max year to 0 to find next period
                bm_np[:, ind_member] = 0


    def calc_ImpFreqCurve(self, kind='obs', var='mort', target_var='abs', window=10, freq_member=0, blocksize=0):

        """ Calclate impact frequency

        Parameters
        ----------
        mort_imp : np.array
            array containing annual mortality

        Returns
        -------
        impact : np.array
            annual deaths
        return_per : np.array
            frequncy corresponding to impact

        """
        if var == 'mort' and blocksize == 0:
            imp, imp_high, imp_low = self.get_block_max_window(kind=kind, var=var, target_var=target_var, window=window)
        else:
            imp = self.get_block_max_window(kind=kind, var=var, window=window, target_var=target_var, blocksize=blocksize)

        if freq_member == 0:
            freq = np.zeros(len(imp))
            freq[:] = 1./(len(imp))
        else: freq = np.ones(len(imp)) * freq_member

        sort_idxs = np.argsort(imp)[::-1]
        # Calculate exceedence frequency
        exceed_freq = np.cumsum(freq[sort_idxs])
        # Set return period and imact exceeding frequency
        return_per = 1 / exceed_freq[::-1]
        imp = imp[sort_idxs][::-1]

        if var == 'mort' and blocksize == 0:
            sort_idxs_high = np.argsort(imp_high)[::-1]
            sort_idxs_low = np.argsort(imp_low)[::-1]

            imp_high = imp_high[sort_idxs_high][::-1]
            imp_low = imp_low[sort_idxs_low][::-1]
        
            return imp.values, imp_high.values, imp_low.values, return_per
        
        else: return imp.values, return_per
    
    def calc_heat_degree_days(self, ts_rel=0.95, ts_abs=None, kind='obs'):
    
        """ Calculates attributubal deaths to temperature and heat.

        Parameters
        ----------
        ts_rel : float
            relative threshold temperature
        ts_abs : float
            absolute threshold temperature
        kind : str
            kind of data to be used for calculation

        Assigns
        -------
        self.heat_degree_days : np.array
            daily heat degree days

        """
        
        if ts_rel is not None:
            ts_temp = self.obs_series.temp.quantile(ts_rel)
        elif ts_abs is not None:
            ts_temp = ts_abs

        # get temperature data & subtract threshold temperature
        if kind == 'obs':
            heat_degree_days = self.obs_series.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_obs = heat_degree_days

        elif kind == 'obs_cf':
            heat_degree_days = self.obs_series.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_obs_cf = heat_degree_days

        elif kind == 'smile':
            heat_degree_days = self.smile365.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_smile = heat_degree_days

        elif kind == 'boosts':
            heat_degree_days = self.boosts365.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_boosts = heat_degree_days

        elif kind == 'hindcast_subseasonal':
            heat_degree_days = self.hindcast365_subs.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_hindcast_subs = heat_degree_days
        elif kind == 'hindcast_seasonal':
            heat_degree_days = self.hindcast365_seas.copy()
            heat_degree_days[heat_degree_days < ts_temp] = 0
            heat_degree_days[heat_degree_days >= ts_temp] = heat_degree_days[heat_degree_days >= ts_temp] - ts_temp
            self.heat_degree_days_hindcast_seas = heat_degree_days


    def fit_gev(self, kind='obs', var='mort', target_var='abs', window=10,
                freq_member=0, blocksize=0,
                max_rp=1000, unc=False, n_samples=1000):
        """Fit GEV distribution to data.

        Parameters
        ----------
        kind : str
            kind of data to be used for calculation
        var : str
            variable to be fitted
        target_var : str
            target variable to be fitted
        window : int
            length of moving window in days
        freq_member : int
            frequency of member to be used

        Returns
        -------
        return_per : np.array
            frequncy corresponding to impact
        gev_params : np.array
            GEV parameters

        """
        # calculate impact frequency
        if blocksize == 0:
            if var == 'mort':
                imp, imp_high, imp_low, return_per = self.calc_ImpFreqCurve(
                    kind=kind, var=var, target_var=target_var,
                    window=window, freq_member=freq_member)
            elif var == 'degree_days' or 'temperature':
                imp, return_per = self.calc_ImpFreqCurve(
                    kind=kind, var=var, target_var=target_var,
                    window=window, freq_member=freq_member)
        else:
            imp = self.get_block_max_window(
                    kind=kind, var=var, target_var=target_var,
                    window=window, blocksize=blocksize)
            imp = imp.to_numpy()

        years = np.arange(1.1, max_rp, 0.1)

        # fit gev distribution
        shape, loc, scale = gev.fit(imp, loc=imp.mean(), scale=imp.std())
        levels = gev.ppf(1 - 1 / years, shape, loc, scale)

        if unc:
            # generate samples by resampling data with replacement
            params = []
            for i in range(n_samples):
                params.append(
                    gev.fit(np.random.choice(imp, size=imp.size, replace=True)))
            levels_CI = []
            for i in range(n_samples):
                levels_CI.append(gev.ppf(1 - 1 / years, *params[i]))
            levels_CI = np.array(levels_CI)
            levels_low = np.quantile(levels_CI, 0.025, axis=0)
            levels_high = np.quantile(levels_CI, 0.975, axis=0)
        else:
            levels_low = None
            levels_high = None

        return levels, levels_high, levels_low, years, shape, loc, scale
    
    def blockdat_for_blockmax(self, kind='obs', var='mort', target_var='abs',
                              window=10, blocksize=0):
        """Get data for blockmax calculation for case of blocksize larger 0"""

        if kind == 'obs' or kind == 'obs_cf' or kind =='boosts':
                    print('Blocksize larger 0 not yet implemented for obs and boosts data')
                    return None
                
        if var == 'mort':
            dat, _, _ = self.dat_for_blockmax(
                kind=kind, var=var, target_var=target_var, window=window)
        elif var == 'degree_days' or var == 'temperature':
            dat = self.dat_for_blockmax(
                kind=kind, var=var, target_var=target_var, window=window)

        if kind == 'smile':
            dat.columns = self.smile365.columns
            data = dat.copy()

        elif kind == 'hindcast_subseasonal':
            dat.columns = self.hindcast365_subs.columns

            dat_cut = self.dat_for_blockmax(
                kind=kind, var='temperature', target_var=target_var, window=window)
            dat_cut.columns = self.hindcast365_subs.columns
            doy_start = 182 # first of july
            doy_end = 243 # last of august
            dat_cut = dat_cut[dat_cut.index >= doy_start]
            dat_cut = dat_cut[dat_cut.index <= doy_end]
            # drop columns where count is less than 30
            dat_cut = dat_cut.dropna(axis=1, thresh=30)
            data = dat[dat_cut.columns]
        elif kind == 'hindcast_seasonal':
            dat.columns = self.hindcast365_seas.columns

            dat_cut = self.dat_for_blockmax(
                kind=kind, var='temperature', target_var=target_var, window=window)
            dat_cut.columns = self.hindcast365_seas.columns
            doy_start = 182
            doy_end = 243
            dat_cut = dat_cut[dat_cut.index >= doy_start]
            dat_cut = dat_cut[dat_cut.index <= doy_end]
            # drop columns where count is less than 50
            dat_cut = dat_cut.dropna(axis=1, thresh=50)
            data = dat[dat_cut.columns]
            
        data_columns = data.columns.tolist()
        if kind == 'smile':
            members = [col.split('_')[0] for col in data_columns]
        else:
            members = [col.split('_e')[0] for col in data_columns]
        members_uni = list(dict.fromkeys(members))

        for m, mem in enumerate(members_uni):
            # select columns that start with ens001
        #            cols = [col for col in data_columns if col.startswith(mem)] #!!! mistake is here!!
            cols = [col for col in data_columns if mem in col]
            member_data = data[cols].copy()
            n_blocks = len(cols) // blocksize
            
            # take n_blocksize columns and melt to 1 column
            for b in range(n_blocks):
                block_data = member_data.iloc[:,
                    b*blocksize:(b+1)*blocksize].melt().value
                block_data.name = mem+'_'+str(b)
                if b == 0 and m == 0:
                    block_data_main = block_data.copy()
                else:
                    block_data_main = pd.concat([block_data_main, block_data], axis=1)

        return block_data_main