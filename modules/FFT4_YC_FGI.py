import os
import datetime
import shutil
import numpy as np
import math
import time

def run_decode_noninteractive(dat_path):
    """
    Run DecodeBin2Ascii.exe non-interactively by auto-sending ENTER
    and wait until the corresponding .txt is created.
    """
    import subprocess
    import os as _os
    import time as _time

    # Resolve absolute paths
    dat_abs = _os.path.abspath(dat_path)
    out_txt = dat_abs + ".txt"

    # Locate the executable (try repo root, alongside script, and modules folder)
    candidates = [
        _os.path.join(_os.getcwd(), 'DecodeBin2Ascii.exe'),
        _os.path.join(_os.path.dirname(__file__), 'DecodeBin2Ascii.exe'),
        _os.path.join(_os.path.dirname(__file__), 'modules', 'DecodeBin2Ascii.exe'),
    ]
    exe_path = next((p for p in candidates if _os.path.exists(p)), None)
    if exe_path is None:
        raise FileNotFoundError("DecodeBin2Ascii.exe not found in working dir or modules folder")

    # Start the decode process in hidden mode
    ps = r"Start-Process -FilePath '" + exe_path.replace("\\","/") + r"' -ArgumentList '" + dat_abs.replace("\\","/") + r"' -WindowStyle Hidden"

    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], check=True)

    # Wait for output file to appear (up to 60s)
    deadline = time.time() + 60
    while not os.path.exists(out_txt) and time.time() < deadline:
        time.sleep(0.2)
    if not os.path.exists(out_txt):
        raise FileNotFoundError(f"Expected output not found: {out_txt}")

    # Wait for the process to finish naturally, or kill it after a timeout
    process_deadline = time.time() + 10  # Give it 10 more seconds to complete
    while time.time() < process_deadline:
        try:
            # Check if DecodeBin2Ascii.exe is still running
            result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq DecodeBin2Ascii.exe", "/NH"],
                                   capture_output=True, text=True)
            if "DecodeBin2Ascii.exe" not in result.stdout:
                # Process has finished naturally
                break
        except:
            pass
        time.sleep(0.5)

    # Kill any remaining DecodeBin2Ascii.exe processes to avoid dialog
    try:
        subprocess.run(["taskkill", "/IM", "DecodeBin2Ascii.exe", "/F"], check=False)
    except subprocess.CalledProcessError:
        pass  # Process might already be gone

    # Longer grace period to ensure files are fully written and handles are closed
    time.sleep(3.0)


if __name__ == "__main__":

    Q_blocxx_1=0
    Q_blocxx_2=0
    Q_blocxx_3=0
    Q_blocxx_4=0
    Q_blocxx_5=0

    os.chdir(os.getcwd())
    pathTreatment = 'DataTreat'


    # verify folder exist , if not create
    if not os.path.exists(pathTreatment):
        os.mkdir(pathTreatment)

    # retrieve all .dat file in current directory 
    files = [file for file in os.listdir(os.getcwd()) if file.endswith(".dat")]
    
    # traitement pour chaque fichier
    for file in files:
        Q_blocxx_1=0
        Q_blocxx_2=0
        Q_blocxx_3=0
        Q_blocxx_4=0
        Q_blocxx_5=0
        all_files = [file for file in os.listdir() if file.endswith(".dat")]
        # recuperation de la date depuis le #
        all_files = sorted(all_files,key=lambda x: datetime.datetime.strptime(x.split('__')[1][2:21], '%Y-%m-%d_%H-%M-%S'),reverse=True)
        # selection du fichier le
        older = all_files[len(all_files) - 1]
        # les dates sont elles toujours même format ?
        date = datetime.datetime.strptime(older.split('__')[1][2:21], '%Y-%m-%d_%H-%M-%S')
        # duplicate file for treatment
        shutil.copy(older, pathTreatment + '/result.dat')
        shutil.copy(older, pathTreatment + '/result_2.dat')
        # move file , now treated
        shutil.move(older, pathTreatment + '/' + older)
        # decode files using DecodeBin2Ascii.exe without manual confirmation
        run_decode_noninteractive(pathTreatment + '/result.dat')
        run_decode_noninteractive(pathTreatment + '/result_2.dat')
        # clean up temporary files
        # os.remove(pathTreatment + '/result.dat')
        # os.remove(pathTreatment + '/result_2.dat')
        # format result.dat.txt for numpy with retry for file locking
        max_retries = 5
        for attempt in range(max_retries):
            try:
                treatFile = open(pathTreatment + '/result.dat.txt', 'r+')
                treatFile_2 = open(pathTreatment + '/result_2.dat.txt', 'r+')
                break  # Success, exit retry loop
            except PermissionError:
                if attempt < max_retries - 1:
                    print(f"File locked, retrying in 1 second... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(1.0)
                else:
                    raise  # Re-raise the exception if all retries failed

        break_line='***************************************'
        str_Qbloxx_1='NameLen: 12 / Name: Courant 1/1 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
        str_Qbloxx_4='NameLen: 12 / Name: Courant 1/4 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
        str_Qbloxx_3='NameLen: 12 / Name: Courant 1/3 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
        str_Qbloxx_2='NameLen: 12 / Name: Courant 1/2 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
        str_Qbloxx_5='NameLen: 12 / Name: Courant 1/5 / DataDirection: 0 / DataType: 8 / FieldLength: 8 / Precision: 3 / UnitLen: 2 / Unit: g / AddDataLen: 43 / Type: 1 / StructureID: 2 / AddData:'
        for tline in treatFile_2.readlines():
            
            test=tline.strip('\n')
           
            if  str_Qbloxx_1 in test  :
                Q_blocxx_1=1
                
            if str_Qbloxx_2 in test :
                Q_blocxx_2=1
                
            if  str_Qbloxx_3 in test :
                Q_blocxx_3=1
                
            if str_Qbloxx_4 in test :
                Q_blocxx_4=1
                
            if str_Qbloxx_5 in test :
                Q_blocxx_5=1 
                
            if test == break_line :          
                print(tline)
  
                
        print('Q_blocxx_5 state :'+str(Q_blocxx_5))
        print('Q_blocxx_4 state :'+str(Q_blocxx_4))
        print('Q_blocxx_3 state :'+str(Q_blocxx_3))
        print('Q_blocxx_2 state :'+str(Q_blocxx_2))
        print('Q_blocxx_1 state :'+str(Q_blocxx_1))

        x = treatFile.read()
        x = x.replace(',', '.')
        x = x.replace('true','1')
        x = x.replace('false','0')
        treatFile.truncate(0)
        treatFile.write(x)
        treatFile.close()
        treatFile_2.close()
        # load M from result.dat.txt
        M = np.loadtxt(pathTreatment + '/result.dat.txt',skiprows=28)
        os.remove(pathTreatment+'/result.dat.txt')
        os.remove(pathTreatment+'/result_2.dat.txt')

        [a,s] = M.shape
        
        Fs = 100  # frequency sampling
        T = 1 / Fs  # sampletime
        L = len(M)  # signal length
        t = np.arange(L-1) * T  # Time  vector
        NFFT = pow(2,math.ceil(math.log2(abs(L))))  # Number of fft filter
        f = Fs*np.linspace(0,1,NFFT)
    
        time_v = np.empty((L,s))
        y_complex = np.empty((NFFT,s),dtype=complex)
        y = np.empty((NFFT,s))
        time_c = np.empty((NFFT,s))
        maxfreq=[0]*s
        print(M)
        for i in range(s-1):
            time_v[:,i] = M[:,i+1]
            y_complex[:,i] = np.fft.fft(M[:,i+1],NFFT)/L
            y[:,i] = 2*abs(y_complex[0:NFFT,i])
            time_c[:,i]= abs(np.fft.ifft(y_complex[:,i],NFFT))*L
            idx = np.where(np.logical_and(f>2, f<3))
            ccl = f[idx[0][0]:np.max(idx)]
            maxindex = np.argmax(y[idx,i])
            maxfreq[i]=ccl[maxindex]

        maxfreq = maxfreq[:-1]   


        # ecriture dans le fichier résultat
        datastring = ''
        for value in maxfreq:
            datastring = datastring+','+str(value)
        if not os.path.exists('FinalData'):
            os.mkdir('FinalData')
        if not os.path.exists('FinalData/Accelerometre_Gantner.dat'):
            resultFile = open('FinalData/Accelerometre_Gantner.dat', 'w')
            header = (
                '"TOA5","Cementys","","","","","","Acquisition accelerometers",,,,,,,,,,\n'
                '"TIMESTAMP","RECORD","Freq1","Freq2","Freq3","Freq4","Freq5","Freq6","Freq7","Freq8","Freq9","Freq10","Freq11","Freq12","Freq13","Freq14","Freq15","Freq16"\n'
                '"TS","RN","","","","","","","","","","","","","","","",""\n'
                '"","","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp","Smp"'
            )
            resultFile.write(header)
        else:
            resultFile = open('FinalData/Accelerometre_Gantner.dat', 'a')
        line = ('\n\"{}\",0'+datastring).format(date)
        resultFile.write(line)
        # ensure immediate flush to disk
        resultFile.flush()
        os.fsync(resultFile.fileno())
        resultFile.close()
