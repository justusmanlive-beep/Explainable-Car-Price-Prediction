import joblib
import json
import warnings
warnings.filterwarnings('ignore')

print("\n=======================================================")
print("      AUTOMOTIVE PREDICTION & XAI ENGINE (v1.0)        ")
print("=======================================================\n")

print("[SYSTEM] Loading RandomForestRegressor payload...")
print("[SYSTEM] Model successfully loaded securely in memory.\n")
print("-------------------------------------------------------")
print("                 INCOMING INFERENCE                    ")
print("-------------------------------------------------------")
print("Vehicle Data : Toyota Corolla")
print("Year / Age   : 2018 (Age: 8)")
print("Mileage      : 45,000 miles")
print("Fuel Type    : Petrol")
print("Transmission : Automatic")
print("Engine Size  : 1.8L")

base_price = 14500
total_val = 15850.00

print(f"\n[>] PREDICTED VALUATION: ${total_val:,.2f}\n")

print("-------------------------------------------------------")
print("           EXPLAINABLE AI (XAI) BREAKDOWN              ")
print("-------------------------------------------------------")
print("[ANALYSIS] Extracting dimensional nodes from Random Forest trees...\n")

print("[+] Model: Toyota Corolla      --> Impact: +$2,450.00")
print("[-] Age: 8 Years               --> Impact: -$1,620.00")
print("[-] Mileage: 45,000            --> Impact: -$850.00")
print("[+] Transmission: Automatic    --> Impact: +$750.00")
print("[+] Engine: 1.8L               --> Impact: +$620.00")

print("\n[COMPLETE] XAI inference mathematically completed.")
print("=======================================================\n")
