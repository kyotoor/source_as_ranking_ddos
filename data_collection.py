from cloudflare import Cloudflare
import pickle
import os
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--api_token', required=True)
accessible_args = parser.parse_args()
api_token_auth = accessible_args.api_token
print("API Token:", api_token_auth)

folder_path = './cloudflare_data/'
os.makedirs(folder_path, exist_ok = True)

class CF_Data_Collect_Model:
    def __init__(self, asn, agg_interval, date_start, date_end):
        self.asn = asn # AS number
        self.agg_interval = agg_interval #15m, 1h, 1d, 1w
        self.date_start = date_start
        self.date_end = date_end
        self.client = Cloudflare(api_token = api_token_auth)

    # Layer3 Attack
    # https://developers.cloudflare.com/api/python/resources/radar/subresources/attacks/subresources/layer3/methods/timeseries/
    def attack_traffic_layer3(self):
        response = self.client.radar.attacks.layer3.timeseries(
            agg_interval = self.agg_interval,
            asn = self.asn, # AS Number
            continent = "",
            date_end = self.date_end,
            date_range = "",
            date_start = self.date_start,
            direction = "ORIGIN",
            ip_version = "",
            location = "",
            metric = "",
            name = "",
            protocol = "",
            normalization= ""
        )
        return response
    
    # Layer7 Attack
    # https://developers.cloudflare.com/api/python/resources/radar/subresources/attacks/subresources/layer7/methods/timeseries/
    def attack_traffic_layer7(self):
        response = self.client.radar.attacks.layer7.timeseries(
            agg_interval = self.agg_interval,
            asn = self.asn, # AS Number
            continent = "",
            date_end = self.date_end,
            date_range = "",
            date_start = self.date_start,
            format = "",
            http_method = "",
            http_version = "",
            ip_version = "",
            location = "",
            mitigation_product = "DDOS",
            name = "", 
            normalization= ""
        )
        return response

class CF_Data_Modify_Model:
    def __init__(self, response):
        self.response = response

    def data_format(self):
        values = self.response.serie_0.values
        values_list = [float(n) for n in values]        
        timestamps = self.response.serie_0.timestamps
        return values_list, timestamps

class CF_Data_Connect_Model:
    def __init__(self, response_list):
        self.response_list = response_list
        
    def data_connect(self):
        values_list = []
        timestamps_list = []

        for i in range(0, len(self.response_list), 1):
            response_ind = self.response_list[i]
            data_collected = CF_Data_Modify_Model(response_ind)
            values, timestamps = data_collected.data_format()
            #print("Values length : ", str(len(values)))
            #print("Timestamps length : ", str(len(timestamps)))

            # Beggining of apending data
            if i == 0:
                values_list.extend(values)
                #print("Add the list for month", str(len(values)))
                timestamps_list.extend(timestamps)
                source_num = values[-1]
                source_list = values_list
            else:
                target_num = values[0]
                
                # avoid 0 dividing
                try:
                    rate = source_num / target_num
                except:
                    rate = self.divide_rescue(source_list, values)
                
                values_list.extend([x * rate for x in values][1:])
                #print("Add the list for month", str(len(values[1:])))
                timestamps_list.extend(timestamps[1:])
                source_num = values[-1]
                source_list = values
        
        return values_list, timestamps_list

    def data_normalize(self):
        values_list, timestamps_list = self.data_connect()
        try:
            values_list_normalized = [(1 / max(values_list)) * x for x in values_list]
        except:
            values_list_normalized = values_list
            
        return values_list_normalized, timestamps_list
        
    def divide_rescue(self, source_list, target_list):
        for i in range(0, len(source_list), 1):
            if source_list[i] > 1e-10 :
                source_num = source_list[i]
                
                for j in range(0, len(target_list), 1):
                    if target_list[j] > 1e-10:
                        target_num = target_list[j]
                        rate = source_num / target_num
                        return rate
        print("!!!The system connected the data forcelly. Be aware this is not accurate!!!")
        return 1.0 

class CF_LIST_GET_MODEL:
    def __init__(self, asn, agg_interval, year_list, month_list):
        self.asn = asn
        self.agg_interval = agg_interval
        self.year_list = year_list
        self.month_list = month_list

    def response_get(self):
        response_list = []
        
        for i in range(0, len(self.year_list), 1):
            for j in range(0, len(self.month_list), 1):
                start_date = "20" + self.year_list[i] + "-" + self. month_list[j] + "-01T00:00:00Z"
                
                if self.month_list[j] == "12":
                    end_date = "20" + str(int(self.year_list[i])+1) + "-" + "01" + "-01T00:00:00Z"
                else:
                    end_date = "20" + self.year_list[i] + "-" + str(int(self.month_list[j])+1).zfill(2) + "-01T00:00:00Z"

                try:
                    attack_ind = CF_Data_Collect_Model(self.asn, self.agg_interval, start_date, end_date)
                    response_ind = attack_ind.attack_traffic_layer7()
                    response_list.append(response_ind)
                    print("Layer7 Got 20" + str(self.year_list[i]) + " " + str(self.month_list[j]))
                except Exception as e:
                    print(e)
                    print("Skipped picking 20" + str(self.year_list[i]) + " " + str(self.month_list[j]))

                # Exit
                if self.year_list[i] == "25" and self.month_list[j] == "12":
                    break

        return response_list

year_list = ["22", "23", "24", "25"]
month_list = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]
agg_interval = "15m"

# asn_list = [
#     "714",     # Apple Inc.
#     "13194",   # Bite Lietuva
#     "57976",   # Blizzard Entertainment
#     "13335",   # Cloudflare
#     "41683",   # EARTH TELEKOMUNIKASYON
#     "48579",   # ELASTX
#     "15830",   # Equinix (as15830)
#     "24115",   # Equinix Internet Exchange - MLPE Route Servers
#     "54825",   # Equinix Metal
#     "31500",   # GNM
#     "15169",   # Google LLC
#     "6939",    # Hurricane Electric
#     "49544",   # i3D.net
#     "8075",    # Microsoft
#     "31898",   # Oracle Cloud Infrastructure
#     "212513",  # OSNET TELEKOM
#     "20473",   # The Constant Company
#     "208414",  # WEDOS Global
#     "10310"    # Yahoo!
# ]

asn_list = ["2516", "17676", "9318", "3786", "4788", "4800", "55836", "55410", "45820", "18403"]

for i in range(0, len(asn_list), 1):
    asn = asn_list[i]
    print(asn)
    
    list_data = CF_LIST_GET_MODEL(asn, agg_interval, year_list, month_list)
    response_list_layer7_ddos = list_data.response_get()
    
    data_connect_values = CF_Data_Connect_Model(response_list_layer7_ddos)
    values_list_layer7_ddos, timestamps_list_layer7_ddos = data_connect_values.data_normalize()
    
    dic_name = folder_path + str(asn)
    os.makedirs(dic_name, exist_ok = True)
    
    with open(dic_name + "/values_list_layer7_ddos.pkl", 'wb') as file:
        pickle.dump(values_list_layer7_ddos, file)
    
    with open(dic_name + "/timestamps_list_layer7_ddos.pkl", 'wb') as file:
        pickle.dump(timestamps_list_layer7_ddos, file)