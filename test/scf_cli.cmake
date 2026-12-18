# Exercises the SCF input grammar, effective thresholds and stopping decisions.
set(suite scf-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
set(header "! RHF STO-3G\n%np 1\n%mem ${cli_memory}\n")
set(geometry [=[%xyz
O   0.00000  -0.07579  0.00000
H   0.86681   0.60144  0.00000
H  -0.86681   0.60144  0.00000
%xyz
]=])
set(water "0 1\n${geometry}")

job(default "${header}${water}" 0
    "SCF base preset = Normal\nMaxIter = 125\nConvCheckMode = 0"
    "Required checks = all of TolE, TolRMSP, TolMaxP, TolErr, TolG, TolX"
    "Max[|]Grad[|]" "Max rot[(]rad[)]" "Hartree-Fock energy = -74[.]942080")

# Check all six preset values on the first build. Extreme can reach the
# roundoff floor on later iterations, so these checks cap every job at one.
function(check_preset name e rms max err g x)
    job("preset-${name}" "! ${name}SCF RHF sto-3g\n%np 1\n%mem ${cli_memory}\n%SCF MaxIter 1 end\n${water}" 1
        "SCF base preset = ${name}\nMaxIter = 1\nConvCheckMode = 0"
        "TolE convergence threshold = ${e} hartree"
        "TolRMSP convergence threshold = ${rms}\n"
        "TolMaxP convergence threshold = ${max}\n"
        "TolErr convergence threshold = ${err}\n"
        "TolG convergence threshold = ${g} hartree"
        "TolX convergence threshold = ${x} rad"
        "RHF did not converge in 1")
endfunction()
check_preset(Sloppy     3.000000e-05 1.000000e-05 1.000000e-04 1.000000e-04 3.000000e-04 3.000000e-04)
check_preset(Loose      1.000000e-05 1.000000e-04 1.000000e-03 5.000000e-04 1.000000e-04 1.000000e-04)
check_preset(Normal     1.000000e-06 1.000000e-06 1.000000e-05 1.000000e-05 5.000000e-05 5.000000e-05)
check_preset(Strong     3.000000e-07 1.000000e-07 3.000000e-06 3.000000e-06 2.000000e-05 2.000000e-05)
check_preset(Tight      1.000000e-08 5.000000e-09 1.000000e-07 5.000000e-07 1.000000e-05 1.000000e-05)
check_preset(VeryTight  1.000000e-09 1.000000e-09 1.000000e-08 1.000000e-08 2.000000e-06 2.000000e-06)
check_preset(ExtraTight 1.000000e-10 1.000000e-10 1.000000e-09 1.000000e-09 2.000000e-07 2.000000e-07)
check_preset(Extreme    1.000000e-14 1.000000e-14 1.000000e-14 1.000000e-14 1.000000e-09 1.000000e-09)

job(preset "! TightSCF cc-pVDZ/C RI-MP2 cc-pVDZ\n%np 1\n%mem ${cli_memory}\n${water}" 0
    "SCF base preset = Tight" "TolE convergence threshold = 1[.]000000e-08"
    "TolRMSP convergence threshold = 5[.]000000e-09" "RI-MP2")
set(block [=[%sCF MaxIter=77
    TolErr 1e-20 TolG 1e-20 TolX 1e-20
    Convergence Strong # resets all six thresholds
    TolE = 2e-8 tOlG=7e-6 TOLx 8e-6
    TolRMSP 4e-7 TolMaxP 6e-6
%EnD
]=])
job(ordered "${header}0 1\n${block}${geometry}" 0
    "SCF base preset = Strong\nMaxIter = 77\nConvCheckMode = 0"
    "TolE convergence threshold = 2[.]000000e-08"
    "TolRMSP convergence threshold = 4[.]000000e-07"
    "TolMaxP convergence threshold = 6[.]000000e-06"
    "TolErr convergence threshold = 3[.]000000e-06"
    "TolG convergence threshold = 7[.]000000e-06"
    "TolX convergence threshold = 8[.]000000e-06")

# With loose limits all six checks pass at step two. Tightening just one
# must block convergence, including when no mode or preset was specified.
set(all "%SCF MaxIter 2 TolE 10 TolRMSP 10 TolMaxP 10 TolErr 10 TolG 10 TolX 10")
job(all-pass "${header}${all} ConvCheckMode 0 end\n${water}" 0 "Hartree-Fock energy = -74[.]889701")
foreach(key IN ITEMS TolE TolRMSP TolMaxP TolErr TolG TolX)
    job(all-${key} "${header}${all} ${key} 1e-8 end\n${water}" 1 "RHF did not converge in 2")
endforeach()

# Checks malformed options before any SCF iterations can run.
function(reject_scf name options reason)
    job("${name}" "${header}%SCF ${options}\n${water}" 1 "${reason}")
endfunction()
reject_scf(duplicate "NormalSCF end\n%scf TightSCF end" "duplicate %SCF")
reject_scf(unknown "Foo 1 end" "unknown SCF option")
reject_scf(bad-preset "Convergence Foo end" "unknown SCF convergence preset")
foreach(mode IN ITEMS 1 2 3)
    reject_scf(mode-${mode} "ConvCheckMode ${mode} end" "Only ConvCheckMode 0")
endforeach()
reject_scf(gradient "TolG 0 end" "positive finite")
reject_scf(rotation "TolX inf end" "positive finite")
reject_scf(iter "MaxIter 0 end" "positive integer")
reject_scf(negative "TolE -1 end" "positive finite")
reject_scf(nan "TolErr NaN end" "positive finite")
reject_scf(invalid "TolMaxP 1e-4x end" "positive finite")
reject_scf(separator "TolE==1e-7 end" "expected a value")
reject_scf(missing "MaxIter end" "expected a value")
reject_scf(empty "end" "requires an option")
reject_scf(unterminated "MaxIter 20\n%mp2" "expected %end or end")

# Check the entire default job and then override one threshold independently.
foreach(method IN ITEMS MP2 RI-MP2 DLPNO-MP2 RI-DLPNO-MP2 CCSD "CCSD(T)" DLPNO-CCSD RI-DLPNO-CCSD)
    set(aux "")
    if(method MATCHES "^RI-")
        set(aux " cc-pVDZ/C")
    endif()
    job("default-${method}" "! ${method} STO-3G${aux}\n%np 1\n%mem ${cli_memory}\n${water}" 0
        "SCF base preset = VeryTight\nMaxIter = 125" "TolG convergence threshold = 2[.]000000e-06")
    job("inherit-${method}" "! ${method} STO-3G${aux}\n%np 1\n%mem ${cli_memory}\n%SCF MaxIter 1 TolG 7e-6 end\n${water}" 1
        "SCF base preset = VeryTight" "TolG convergence threshold = 7[.]000000e-06"
        "TolE convergence threshold = 1[.]000000e-09" "RHF did not converge in 1")
endforeach()
job(override "! NormalSCF MP2 STO-3G\n%np 1\n%mem ${cli_memory}\n%SCF MaxIter 1 end\n${water}" 1
    "SCF base preset = Normal" "TolE convergence threshold = 1[.]000000e-06")

job(trah "${header}%scf Optimizer TRAH end\n${water}" 0
    "TRAH entry=requested" "Hartree-Fock energy = -74[.]942080")
job(auto-trah "${header}%scf Optimizer Auto AutoTRAHIter 2 AutoTRAHNInter 2 AutoTRAHTol 1e6 end\n${water}" 0
    "TRAH entry=slow convergence" "Hartree-Fock energy = -74[.]942080")
reject_scf(optimizer "Optimizer Unknown end" "SCF Optimizer")
reject_scf(window "AutoTRAHNInter 1 end" "Invalid")
reject_scf(start "AutoTRAHIter 0 end" "Invalid")
reject_scf(factor "AutoTRAHTol 0 end" "positive finite")
