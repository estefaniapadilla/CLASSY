# -*- coding: utf-8 -*-

# Commented out IPython magic to ensure Python compatibility.
from numpy import *
import numpy as np
from scipy.optimize import *
import matplotlib.pyplot as plt
import pandas as pd
from astropy.io import ascii
from astropy.io import fits
import os
from scipy.interpolate import interp1d, UnivariateSpline
from scipy.signal import medfilt
from scipy.signal import savgol_filter
import spectrapepper as spep
from specutils import Spectrum1D
from specutils.manipulation import FluxConservingResampler, LinearInterpolatedResampler, SplineInterpolatedResampler
from astropy import units as u
from scipy.interpolate import InterpolatedUnivariateSpline





#preset parameters
#w0 = 3500
#nw = 1000 # original data
nw= 1299 #lco data
#nw = 784
#w1 = 10000
#dwlog = np.log(w1 / w0) / nw
#numSplinePoints= 13
numSplinePoints= 130


## get the wavelength 
def fitshdr_to_wave(hdr):
    crval = float(hdr['CRVAL1'])
    crpix = float(hdr['CRPIX1'])
    # Convert crpix to be zero indexed
    crpix -= 1
    if 'CDELT1' in hdr.keys():
        cdelt = float(hdr['CDELT1'])
    else:
        cdelt = float(hdr['CD1_1'])
    npix = float(hdr['NAXIS1'])
    lam = np.arange(crval - cdelt * crpix ,
                    crval + cdelt * (npix - crpix) - 1e-4,
                    cdelt)
    return lam

##derredend the spectrum

def deredshift(wavelength, z):
    return wavelength / (1 + z)


### contiuum removal
def normalise_spectrum(flux):
    # Handle NaN values by removing them before calculating min and max
    flux = np.asarray(flux)
    valid_flux = flux[~np.isnan(flux)]

    #if len(flux) == 0 or min(flux) == max(flux):  # No data
    if len(flux) == 0:
        fluxNorm = np.zeros(len(flux))
    else:
        #print("Min and max of flux:", np.min(flux), np.max(flux))  # Debug statement
        fluxNorm = (flux - np.min(flux)) / (np.max(flux) - np.min(flux)) 

    # Replace NaN values back into the normalized array
    fluxNorm[np.isnan(flux)] = np.nan       

    return fluxNorm

def spline_fit(wave, flux, numSplinePoints, minindex, maxindex):
        #continuum = np.zeros(int(nw)) + 1
        continuum = np.zeros(len(wave)) + 1

        # Interpolate NaN values in flux
        nans = np.isnan(flux)
        flux[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), flux[~nans])

        if (maxindex - minindex) > 5:
            #print(wave[minindex], wave[maxindex + 1], 'wvaes')
            spline = UnivariateSpline(wave[minindex:maxindex + 1], flux[minindex:maxindex + 1], k=2)
            splineWave = np.linspace(wave[minindex], wave[maxindex], num=numSplinePoints, endpoint=True)
            splinePoints = spline(splineWave)

            splineMore = UnivariateSpline(splineWave, splinePoints, k=3)
            splinePointsMore = splineMore(wave[minindex:maxindex + 1])

            continuum[minindex:maxindex + 1] = splinePointsMore
        else:
            print("WARNING: LESS THAN 6 POINTS IN SPECTRUM")

        return continuum

       

def zero_non_overlap_part(array, minIndex, maxIndex, outerVal=0.):
    slicedArray = np.copy(array)
    if minIndex > 0:
        slicedArray[0:minIndex] = outerVal * np.ones(minIndex)
    if maxIndex < len(array):
        slicedArray[maxIndex:] = outerVal * np.ones(len(array) - maxIndex)

    return slicedArray

def continuum_removal(wave, flux, numSplinePoints, minIndex, maxIndex):
        flux = flux + 1  # Important to keep this as +1
        contRemovedFlux = np.copy(flux)

        splineFit = spline_fit(wave, flux, numSplinePoints, minIndex, maxIndex)
        contRemovedFlux[minIndex:maxIndex + 1] = flux[minIndex:maxIndex + 1] / splineFit[minIndex:maxIndex + 1]
        contRemovedFluxNorm = normalise_spectrum(contRemovedFlux - 1)
        contRemovedFluxNorm = zero_non_overlap_part(contRemovedFluxNorm, minIndex, maxIndex)
        return contRemovedFluxNorm, splineFit - 1


##### log wavelength

def vectorised_log_binning(wave, flux):
        """ Vectorised code version of the self._original_log_binning (for improved speed since this is the most called
        function in the script during training). This is complicated, but it has been tested to match the slower
        looping method """

        w0 = min(wave)
        w1= max(wave)
        dwlog = np.log(w1 / w0) / nw

        spec = np.array([wave, flux]).T
        mask = (wave >= w0) & (wave < w1)
        spec = spec[mask]
        wave, flux = spec.T
        try:
            fluxOut = np.zeros(int(nw))
            waveMiddle = wave[1:-1]
            waveTake1Index = wave[:-2]
            wavePlus1Index = wave[2:]
            s0List = 0.5 * (waveTake1Index + waveMiddle)
            s1List = 0.5 * (waveMiddle + wavePlus1Index)
            s0First = 0.5 * (3 * wave[0] - wave[1])
            s0Last = 0.5 * (wave[-2] + wave[-1])
            s1First = 0.5 * (wave[0] + wave[1])
            s1Last = 0.5 * (3 * wave[-1] - wave[-2])
            s0List = np.concatenate([[s0First], s0List, [s0Last]])
            s1List = np.concatenate([[s1First], s1List, [s1Last]])
            s0LogList = np.log(s0List / w0) / dwlog + 1
            s1LogList = np.log(s1List / w0) / dwlog + 1
            dnuList = s1List - s0List

            s0LogListInt = s0LogList.astype(int)
            s1LogListInt = s1LogList.astype(int)
            numOfJLoops = s1LogListInt - s0LogListInt
            jIndexes = np.flatnonzero(numOfJLoops)
            jIndexVals = s0LogListInt[jIndexes]
            prependZero = jIndexVals[0] if jIndexVals[0] < 0 else False
            if prependZero is not False:
                jIndexVals[0] = 0
                numOfJLoops[0] += prependZero
            numOfJLoops = (numOfJLoops[jIndexes])[jIndexVals < nw]
            fluxValList = ((flux * 1 / (s1LogList - s0LogList) * dnuList)[jIndexes])[jIndexVals < nw]
            fluxValList = np.repeat(fluxValList, numOfJLoops)
            minJ = min(jIndexVals)
            maxJ = (max(jIndexVals) + numOfJLoops[-1]) if (max(jIndexVals) + numOfJLoops[-1] < nw) else nw
            fluxOut[minJ:maxJ] = fluxValList[:(maxJ - minJ)]

            return fluxOut
        
        except Exception as e:
            print("here")
            print(e)
            #print('wave', wave)
            #print('flux', flux)
            print("########################################ERROR#######################################\n\n\n\n")
            return np.zeros(nw)
        
def min_max_index(flux, outerVal=0):
    """ 
    :param flux: 
    :param outerVal: is the scalar value in all entries before the minimum and after the maximum index
    :return: 
    """
    nonZeros = np.where(flux != outerVal)[0]
    if nonZeros.size:
        minIndex, maxIndex = min(nonZeros), max(nonZeros)
    else:
        minIndex, maxIndex = len(flux), len(flux)

    return minIndex, maxIndex

#bin the data to have a common wavelenght grid
def bin_data(wave, flux): 
     #grid = np.linspace(3500,9000,1101)
     grid = np.linspace(min(wave),max(wave),1101)
     interpolated_fluxes = interp1d(wave, flux, kind='linear')(grid)
     return grid, interpolated_fluxes

     
        
def log_wavelength(wave, flux):
    # Set up log wavelength array bins
    w0 = min(wave)
    w1= max(wave)
    dwlog = np.log(w1 / w0) / nw
    wlog = w0 * np.exp(np.arange(0, nw) * dwlog)
    
    fluxOut = vectorised_log_binning(wave, flux)
    # fluxOut = self._original_log_binning(wave, flux)

    minIndex, maxIndex = min_max_index(fluxOut, outerVal=0)

    return wlog, fluxOut, minIndex, maxIndex

def mean_zero(flux, minindex, maxindex):
        """mean zero flux"""
        meanflux = np.mean(flux[minindex:maxindex])
        meanzeroflux = flux - meanflux
        meanzeroflux[0:minindex] = flux[0:minindex]
        meanzeroflux[maxindex + 1:] = flux[maxindex + 1:]

        return meanzeroflux

def apodize(flux, minindex, maxindex, outerVal=0):
    """apodize with 5% cosine bell"""
    percent = 0.02
    fluxout = np.copy(flux) - outerVal

    nsquash = int(nw * percent)
    for i in range(0, nsquash):
        arg = np.pi * i / (nsquash - 1)
        factor = 0.5 * (1 - np.cos(arg))
        if (minindex + i < nw) and (maxindex - i >= 0):
            fluxout[minindex + i] = factor * fluxout[minindex + i]
            fluxout[maxindex - i] = factor * fluxout[maxindex - i]
        else:
            print("INVALID FLUX IN PREPROCESSING.PY APODIZE()")
            print("MININDEX=%d, i=%d" % (minindex, i))
            break

    if outerVal != 0:
        fluxout = fluxout + outerVal
        fluxout = zero_non_overlap_part(fluxout, minindex, maxindex, outerVal=outerVal)

    return fluxout



def remove_spikes_carbox_II(wave, flux, step=200):
    """
    Remove spikes in a spectrum by replacing them with the mean average within each step range.
    
    Parameters:
        wave (array-like): Wavelength data.
        flux (array-like): Flux data.
        step (int): Size of the step in wavelength.
        threshold (float): Threshold for spike detection.

    Returns:
        array-like: Flux with spikes removed.
    """
    # Convert wave to NumPy array
    wave = np.array(wave)
    
    # Initialize an empty array to store the corrected flux
    corrected_flux = np.copy(flux)
    threshold = 3
    all_masks =[]
    
    # Iterate through each step range
    for i in range(0, len(wave), step):
        start_index = i
        end_index = min(i + step, len(wave))

        # #if wave[start_index] >= 6000 and wave[start_index] <=7000:
        # if wave[start_index] >= 6000 and wave[start_index] <= 7000:
        #     #set mask to false in this range
        #     mask = np.zeros(end_index - start_index, dtype=bool)
        #     all_masks.append(mask)
        #     continue

        # if wave[end_index - 1] >= 6000 and  wave[end_index - 1] <=7000:
        #     #set mask to false in this range
        #     mask = np.zeros(end_index - start_index, dtype=bool)
        #     all_masks.append(mask)

        #     continue

        # Print values for debugging
      

        # Check if any wavelength within the step range falls within the range 6000 to 7000
        filtered_wavelengths = filter(lambda w: 6100 <= w <= 7000, wave[start_index:end_index])

        # Check if any wavelength falls within the range
        in_range = len(list(filtered_wavelengths)) > 0


        if in_range:
            # Set mask to False in this range
            mask = np.zeros(end_index - start_index, dtype=bool)
            all_masks.append(mask)
            continue
        
     
        # Calculate mean average flux within the step range
        #print("start_index:", start_index)
        #print("end_index:", end_index)
        mean_flux = np.mean(flux[start_index:end_index])

        # find how many stds away the value is
        std = np.std(flux[start_index:end_index])
        z_score = (flux[start_index:end_index] - mean_flux)/std
        mask = (np.abs(z_score) > threshold) 
        all_masks.append(mask)
        new_mean = np.mean(flux[start_index:end_index][~mask])
        corrected_flux[start_index:end_index][mask] = new_mean
        
    return corrected_flux, np.concatenate(all_masks) 

def remove_spikes_carbox(wave, flux, step=200):
    """
    Remove spikes in a spectrum by replacing them with the mean average within each step range.
    
    Parameters:
        wave (array-like): Wavelength data.
        flux (array-like): Flux data.
        step (int): Size of the step in wavelength.
        threshold (float): Threshold for spike detection.

    Returns:
        array-like: Flux with spikes removed.
    """
    # Convert wave to NumPy array
    wave = np.array(wave)
    all_masks =[]
    # Initialize an empty array to store the corrected flux
    corrected_flux = np.copy(flux)
    
    
    # Iterate through each step range
    for i in range(0, len(wave), step):
        start_index = i
        end_index = min(i + step, len(wave))

        # Calculate mean average flux within the step range
        mean_flux = np.mean(flux[start_index:end_index])

        # find how many stds away the value is
        std = np.std(flux[start_index:end_index])
        threshold = 3# Adjust multiplier as needed
        z_score = (flux[start_index:end_index] - mean_flux)/std
        
        #mask = (np.abs(z_score) > threshold) & (np.abs(z_total) > threshold)
        mask= (np.abs(z_score) > threshold) 
        all_masks.append(mask)
        new_mean = np.mean(flux[start_index:end_index][~mask])
        corrected_flux[start_index:end_index][mask] = new_mean
        



        #corrected_flux_l = spep.cosmicdd(flux(wave<600), th=100, asy=0.6745, m=5)  # from Whitaker and Hayes
        #corrected_flux_r  = spep.cosmicdd(flux(wave>7000), th=100, asy=0.6745, m=5)  # from Whitaker and Hayes
        #flux_middle = flux(wave>600 and wave <7000)
        
    return corrected_flux , np.concatenate(all_masks)



def smooth_savgol(flux):
    window_size = 31  # Window size (must be odd)
    poly_order = 5    # Polynomial order
    smoothed_y = savgol_filter(flux, window_size, poly_order)
    return smoothed_y
     

def calculate_snr(flux, step):
    smoothed_y = smooth_savgol(flux)

    #carbox technique to get the std at each point
    for i in range(0, len(flux), step):
        start_index = i
        end_index = min(i + step, len(flux))
        residual = flux[start_index:end_index] - smoothed_y[start_index:end_index]
        noise = np.std(residual)

    #calculate SNR 
    print(noise, 'noise', len(flux), 'flux lenght')
    SNR = np.mean(flux/noise)

    return SNR


 ##pandas dataframe, data manipulation    
def extend_data_range(wave, flux, extension=10):
    """
    Extend the data range slightly to mitigate sharp edges in spline fitting.
    """
    wave_extended = np.concatenate((np.linspace(wave[0] - extension, wave[0], extension), wave, np.linspace(wave[-1], wave[-1] + extension, extension)))
    flux_extended = np.concatenate((np.full(extension, flux[0]), flux, np.full(extension, flux[-1])))
    return wave_extended, flux_extended

def to_numeric_if_possible(col):
    '''
     Convert column names to numeric values where possible
    '''
    try:
        return float(col)
    except ValueError:
        return col
    

def resample_spectrum(flux, wavelenght):
    wavelength = np.asarray(wavelenght)* u.AA 
    flux = np.asarray(flux.values, dtype=float)* u.Unit('erg cm-2 s-1 AA-1') 
    input_spec = Spectrum1D(spectral_axis=wavelength, flux=flux)
    new_disp_grid = np.arange(3503, 9640, 3) * u.AA
    linear = LinearInterpolatedResampler()
    new_spec_lin = linear(input_spec, new_disp_grid)  
    new_wave , new_flux = np.array(new_spec_lin.spectral_axis), np.array(new_spec_lin.flux)
    return pd.Series(new_flux, index=new_wave)
    

