import shutil
import numpy as np
import os
import matplotlib.pyplot as plt
import time
import subprocess

# Get list of .dat files in data folder
dat_files = [f for f in os.listdir('data') if f.endswith('.dat')]

# Create output directory if it doesn't exist
os.makedirs('output', exist_ok=True)

# Process each .dat file
for dat_file in dat_files:
    if os.path.exists(os.path.join('output', dat_file + '.txt')):
        continue
    input_path = os.path.join('data', dat_file)
    
    # Run DecodeBin2Ascii.exe on the file with subprocess to avoid clicking OK
    process = subprocess.Popen(['DecodeBin2Ascii.exe', input_path], 
                             stdout=subprocess.DEVNULL, 
                             stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    process.communicate()  # Wait for process to complete
    
    # Copy the decoded .txt file from data folder to output folder
    txt_file = dat_file + '.txt'
    src_path = os.path.join('data', txt_file)
    dst_path = os.path.join('output', txt_file)
    shutil.move(src_path, dst_path)

    treatFile = open(dst_path, 'r+')
    break_line='***************************************'
    str_Qbloxx_1='NameLen: 12 / Name: Courant 1/1 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
    str_Qbloxx_4='NameLen: 12 / Name: Courant 1/4 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
    str_Qbloxx_3='NameLen: 12 / Name: Courant 1/3 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
    str_Qbloxx_2='NameLen: 12 / Name: Courant 1/2 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
    str_Qbloxx_5='NameLen: 12 / Name: Courant 1/5 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'

    x = treatFile.read()
    x = x.replace(',', '.')
    x = x.replace('true','1')
    x = x.replace('false','0')
    treatFile.truncate(0)
    treatFile.write(x)
    treatFile.close()

    # data = np.loadtxt(dst_path, skiprows=28)
    # s = data.shape[1]
    # Fs = 100  # frequency sampling
    # T = 1 / Fs  # sampletime
    # L = len(data)  # signal length
    # NFFT = int(pow(2, np.ceil(np.log2(abs(L)))))  # Number of fft filter
    # f = Fs*np.linspace(0, 1, int(NFFT))  # Frequency vector

    # time_v = np.empty((L,s))
    # y_complex = np.empty((NFFT,s),dtype=complex)
    # y = np.empty((NFFT,s))
    # time_c = np.empty((NFFT,s))
    # maxfreq=[0]*s
    # for i in range(s-1):
    #     time_v[:,i] = data[:,i+1]
    #     y_complex[:,i] = np.fft.fft(data[:,i+1],NFFT)/L
    #     y[:,i] = 2*np.abs(y_complex[:,i])
    #     time_c[:,i]= np.abs(np.fft.ifft(y_complex[:,i],NFFT))*L
    #     idx = np.where(np.logical_and(f>2, f<3))
    #     ccl = f[idx[0][0]:np.max(idx)]
    #     maxindex = np.argmax(y[idx,i])
    #     try:
    #         maxfreq[i]=ccl[maxindex]
    #     except:
    #         maxfreq[i]=ccl[maxindex-1]
    # maxfreq = maxfreq[:-1]