# -*- coding: utf-8 -*-

# Commented out IPython magic to ensure Python compatibility.
from numpy import *
import numpy as np
import pandas as pd
from processing_tools import *
import processing_tools as pt
from scipy.interpolate import CubicSpline



#phase_binned = np.array([-12, -8, -4, 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,100,150,200,300])
phase_binned = np.array([-7, 0, 7])

classification_mapping = {
    '91bg': 'Ia-91bg',
    'Ia': 'Ia-norm',
    '91T': 'Ia-91T',
    '02cx': 'Iax',
    '02ic': 'Ia-csm',
    'Ia_pec': 'Ia-pec',
    'Ic': 'Ibc',
    'Ib': 'Ibc',
    'IIP': 'II',
    'IIb': 'II',
    'IIL': 'II',
    'Ib-norm': 'Ibc',
    'Ic-norm': 'Ibc',
}

## pandas dataframe, data manipulation    
# def extend_data_range(wave, flux, extension=100):
#     """
#     Extend the data range slightly to mitigate sharp edges in spline fitting.
#     """
#     wave_extended = np.concatenate((np.linspace(wave[0] - extension, wave[0], extension), wave, np.linspace(wave[-1], wave[-1] + extension, extension)))
#     flux_extended = np.concatenate((np.full(extension, flux[0]), flux, np.full(extension, flux[-1])))
#     print(f"Extended wave from {wave[-1]} to {wave_extended[-1]}")
#     return wave_extended, flux_extended

def extend_data_range(wave, flux, extension=100, degree=3):
    """
    Extend the data range at the end to match the shape of the continuum fit.
    """
    # Fit a polynomial to the last part of the data
    p = np.poly1d(np.polyfit(wave[-extension:], flux[-extension:], degree))
    
    # Create the extension based on the polynomial
    end_extension_wave = np.linspace(wave[-1], wave[-1] + extension, extension)
    end_extension_flux = p(end_extension_wave - wave[-1] + wave[-extension])
    
    wave_extended = np.concatenate((wave, end_extension_wave))
    flux_extended = np.concatenate((flux, end_extension_flux))

    #print(f"Extended wave from {wave[-1]} to {wave_extended[-1]}")
    return wave_extended, flux_extended

def to_numeric_if_possible(col):
    """
     Convert column names to numeric values where possible
    """
    try:
        return float(col)
    except ValueError:
        return col
    

def medfilt_smooth(wave, flux, w0, w1, smooth=6):
    nw =1000
    w0 =3500
    w1=10000
    flux = np.asarray(flux, dtype=float)
    wDensity = (w1 - w0) / nw  # Average wavelength spacing
    wavelengthDensity = (max(wave) - min(wave)) / len(wave)
    filterSize = int(wDensity / wavelengthDensity * smooth / 2) * 2 + 1
    preFiltered = medfilt(flux, kernel_size=filterSize)
    return preFiltered

def process_row(row, original_wavelengths, numSplinePoints):
    z = row['redshift']
    
    # Deredshift
    deredshifted_wavelengths = [pt.deredshift(float(col), z) for col in original_wavelengths]
    flux_values = row[:-4].values

    #extend the data so we can interpolate
    deredshifted_wavelengths= np.concatenate((deredshifted_wavelengths,[original_wavelengths[-1]]))
    flux_values = np.concatenate((flux_values, [flux_values[-1]]))

    #interpolate
    f = interp1d(deredshifted_wavelengths, flux_values, kind='linear', bounds_error=False, fill_value="extrapolate")
   
    deredshifted_flux = f(original_wavelengths)
    filtered_wavelengths = original_wavelengths
    # Filter out wavelengths greater than 9800
    #valid_indices = original_wavelengths < 9800
    #filtered_wavelengths = original_wavelengths[valid_indices]
    #deredshifted_flux = deredshifted_flux[valid_indices]
    
    # Log Transform
    wave = np.asarray(filtered_wavelengths, dtype=float)
    flux = np.asarray(deredshifted_flux, dtype=float)
    fluxnorm = pt.normalise_spectrum(flux)
    wlog, fluxOut, minIndex, maxIndex = pt.log_wavelength(wave, fluxnorm)
    
    # Continuum Removal fist extend the data so it can do a better fit on the edges
    #original
    #cont_removed_flux, cont = pt.continuum_removal(wlog, fluxOut, numSplinePoints, minIndex, maxIndex-1)
    extension =100
    wLog_extended, fluxOut_extended = extend_data_range(wlog, fluxOut, extension=extension)
    minindex, maxindex = pt.min_max_index(fluxOut_extended)
    cont_removed_flux, cont = pt.continuum_removal(wLog_extended, fluxOut_extended, numSplinePoints, minindex, maxindex-1)

    # plt.plot(wlog, fluxOut, label='log space')
    # plt.plot(wLog_extended, cont, label= 'cont')
    # plt.plot(wLog_extended, cont_removed_flux, label = 'cont removed')
    # plt.legend()
    # plt.show()

    # Trim the extended values
    cont_removed_flux = cont_removed_flux[:-extension]
    cont = cont[:-extension]

    # assert len(cont_removed_flux) == len(wlog), "Output length does not match original input length after trimming"
    # assert len(cont) == len(wlog), "Spline fit length does not match original input length after trimming"

    
    #apodize 
    mean_zero = pt.mean_zero(cont_removed_flux,minIndex, maxIndex)
    apodized_flux = pt.apodize(mean_zero, minIndex, maxIndex, outerVal=0)
    
    # Normalization
    medianFiltered = medfilt(apodized_flux, kernel_size=1)  # filterSize)
    normalized_flux = pt.normalise_spectrum(medianFiltered)
    #normalized_flux = pt.normalise_spectrum(cont_removed_flux)
    
    return(
        pd.Series(deredshifted_flux, index=filtered_wavelengths), 
        pd.Series(fluxOut, index=wlog), 
        pd.Series(cont_removed_flux, index=wlog), 
        pd.Series(cont, index=wlog), 
        pd.Series(apodized_flux, index=wlog),
        pd.Series(normalized_flux, index=wlog)
    )
    

#convert phase values to numeric values
def convert_phase(phase):
    #if phase starts with 'm' then it is a negative value
    if phase[0] == 'm':
        value=  -1*int(phase[1:])
    else:
        value = int(phase[1:])

    return value

def find_nearest(phase):
    idx = (np.abs(phase - phase_binned)).argmin()
    return phase_binned[idx]


#normalize the data row by row 
def normalize_row(row):
    return (row - row.min()) / (row.max() - row.min())

def divide_mean(row):
    return row/row.mean()


mutual_classes = ['II','Ia-norm', 'Iax', 'Ia-91T', 'Ia-91bg', 'Ibc']

def process_df_max(df):
    df = df.drop(columns=['Unnamed: 0'])
    #check if there is a phase_numeric column
    if 'phase_numeric' in df.columns:
        df['phase_binned'] = df['phase_numeric'].apply(find_nearest) 
    else:
        # this means it's the lco data and it has a name column
        df['phase_numeric'] = df['phase'].apply(convert_phase)
        df = df.drop(columns=['phase', 'name'])
        df['phase_binned'] = df['phase_numeric'].apply(find_nearest)
        
    df_max = df[df['phase_binned'] == 0].copy()
    #print(df_max.shape)
    #df_max['classification'] = df_max['classification'].replace(classification_mapping)
    df_max.loc[:, 'classification'] = df_max['classification'].replace(classification_mapping)
    df_max = df_max[df_max['classification'].isin(mutual_classes)]
    df_max = df_max.drop(columns=['phase_numeric', 'phase_binned'])
   
    return df_max


def crop_to_8k(df, max_wave=8000):
    """Keep only the wavelength columns below max_wave (in Angstrom); other columns are kept.

    Turns the Hugging Face file dash_oversampled_lcogrid.csv (3503-9638 A) into
    dash_oversampled_lcogrid_8k.csv (3503-7997 A), the training set of the released model.
    """
    def keep(col):
        try:
            return float(col) < max_wave
        except ValueError:
            return True
    return df[[c for c in df.columns if keep(c)]]


HF_REPO = 'estepadilla/sne_classifier'


def read_training_templates(path='dash_oversampled_lcogrid_8k.csv'):
    """Training templates on the common grid (output of 03b): the local file if it exists,
    otherwise downloaded from Hugging Face and cut at 8000 A (identical to the 03b output)."""
    import os
    if os.path.exists(path):
        return pd.read_csv(path)
    from huggingface_hub import hf_hub_download
    return crop_to_8k(pd.read_csv(hf_hub_download(HF_REPO, 'dash_oversampled_lcogrid.csv')))


def read_lco_test(path='lco_dashgrid_preprocessed_8k.csv'):
    """LCO spectra on the common grid: the local file if it exists, otherwise from Hugging Face."""
    import os
    if os.path.exists(path):
        return pd.read_csv(path)
    from huggingface_hub import hf_hub_download
    return pd.read_csv(hf_hub_download(HF_REPO, 'lco_dashgrid_preprocessed_8k.csv'))
