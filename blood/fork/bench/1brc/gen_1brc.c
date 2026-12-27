// Authentic deterministic 1BRC dataset generator using the exact 413 stations from gunnarmorling/1brc CreateMeasurements.java.
// Usage: ./gen_1brc <num_rows> <out_path>
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const char *name;
    uint32_t len;
    double mean;
    int32_t mean_tenths;
} Station;

static const Station STATIONS[413] = {
    { "Abha", 4, 18.0, 180 },
    { "Abidjan", 7, 26.0, 260 },
    { "Ab\303\251ch\303\251", 8, 29.4, 294 },
    { "Accra", 5, 26.4, 264 },
    { "Addis Ababa", 11, 16.0, 160 },
    { "Adelaide", 8, 17.3, 173 },
    { "Aden", 4, 29.1, 291 },
    { "Ahvaz", 5, 25.4, 254 },
    { "Albuquerque", 11, 14.0, 140 },
    { "Alexandra", 9, 11.0, 110 },
    { "Alexandria", 10, 20.0, 200 },
    { "Algiers", 7, 18.2, 182 },
    { "Alice Springs", 13, 21.0, 210 },
    { "Almaty", 6, 10.0, 100 },
    { "Amsterdam", 9, 10.2, 102 },
    { "Anadyr", 6, -6.9, -69 },
    { "Anchorage", 9, 2.8, 28 },
    { "Andorra la Vella", 16, 9.8, 98 },
    { "Ankara", 6, 12.0, 120 },
    { "Antananarivo", 12, 17.9, 179 },
    { "Antsiranana", 11, 25.2, 252 },
    { "Arkhangelsk", 11, 1.3, 13 },
    { "Ashgabat", 8, 17.1, 171 },
    { "Asmara", 6, 15.6, 156 },
    { "Assab", 5, 30.5, 305 },
    { "Astana", 6, 3.5, 35 },
    { "Athens", 6, 19.2, 192 },
    { "Atlanta", 7, 17.0, 170 },
    { "Auckland", 8, 15.2, 152 },
    { "Austin", 6, 20.7, 207 },
    { "Baghdad", 7, 22.77, 228 },
    { "Baguio", 6, 19.5, 195 },
    { "Baku", 4, 15.1, 151 },
    { "Baltimore", 9, 13.1, 131 },
    { "Bamako", 6, 27.8, 278 },
    { "Bangkok", 7, 28.6, 286 },
    { "Bangui", 6, 26.0, 260 },
    { "Banjul", 6, 26.0, 260 },
    { "Barcelona", 9, 18.2, 182 },
    { "Bata", 4, 25.1, 251 },
    { "Batumi", 6, 14.0, 140 },
    { "Beijing", 7, 12.9, 129 },
    { "Beirut", 6, 20.9, 209 },
    { "Belgrade", 8, 12.5, 125 },
    { "Belize City", 11, 26.7, 267 },
    { "Benghazi", 8, 19.9, 199 },
    { "Bergen", 6, 7.7, 77 },
    { "Berlin", 6, 10.3, 103 },
    { "Bilbao", 6, 14.7, 147 },
    { "Birao", 5, 26.5, 265 },
    { "Bishkek", 7, 11.3, 113 },
    { "Bissau", 6, 27.0, 270 },
    { "Blantyre", 8, 22.2, 222 },
    { "Bloemfontein", 12, 15.6, 156 },
    { "Boise", 5, 11.4, 114 },
    { "Bordeaux", 8, 14.2, 142 },
    { "Bosaso", 6, 30.0, 300 },
    { "Boston", 6, 10.9, 109 },
    { "Bouak\303\251", 7, 26.0, 260 },
    { "Bratislava", 10, 10.5, 105 },
    { "Brazzaville", 11, 25.0, 250 },
    { "Bridgetown", 10, 27.0, 270 },
    { "Brisbane", 8, 21.4, 214 },
    { "Brussels", 8, 10.5, 105 },
    { "Bucharest", 9, 10.8, 108 },
    { "Budapest", 8, 11.3, 113 },
    { "Bujumbura", 9, 23.8, 238 },
    { "Bulawayo", 8, 18.9, 189 },
    { "Burnie", 6, 13.1, 131 },
    { "Busan", 5, 15.0, 150 },
    { "Cabo San Lucas", 14, 23.9, 239 },
    { "Cairns", 6, 25.0, 250 },
    { "Cairo", 5, 21.4, 214 },
    { "Calgary", 7, 4.4, 44 },
    { "Canberra", 8, 13.1, 131 },
    { "Cape Town", 9, 16.2, 162 },
    { "Changsha", 8, 17.4, 174 },
    { "Charlotte", 9, 16.1, 161 },
    { "Chiang Mai", 10, 25.8, 258 },
    { "Chicago", 7, 9.8, 98 },
    { "Chihuahua", 9, 18.6, 186 },
    { "Chi\310\231in\304\203u", 10, 10.2, 102 },
    { "Chittagong", 10, 25.9, 259 },
    { "Chongqing", 9, 18.6, 186 },
    { "Christchurch", 12, 12.2, 122 },
    { "City of San Marino", 18, 11.8, 118 },
    { "Colombo", 7, 27.4, 274 },
    { "Columbus", 8, 11.7, 117 },
    { "Conakry", 7, 26.4, 264 },
    { "Copenhagen", 10, 9.1, 91 },
    { "Cotonou", 7, 27.2, 272 },
    { "Cracow", 6, 9.3, 93 },
    { "Da Lat", 6, 17.9, 179 },
    { "Da Nang", 7, 25.8, 258 },
    { "Dakar", 5, 24.0, 240 },
    { "Dallas", 6, 19.0, 190 },
    { "Damascus", 8, 17.0, 170 },
    { "Dampier", 7, 26.4, 264 },
    { "Dar es Salaam", 13, 25.8, 258 },
    { "Darwin", 6, 27.6, 276 },
    { "Denpasar", 8, 23.7, 237 },
    { "Denver", 6, 10.4, 104 },
    { "Detroit", 7, 10.0, 100 },
    { "Dhaka", 5, 25.9, 259 },
    { "Dikson", 6, -11.1, -111 },
    { "Dili", 4, 26.6, 266 },
    { "Djibouti", 8, 29.9, 299 },
    { "Dodoma", 6, 22.7, 227 },
    { "Dolisie", 7, 24.0, 240 },
    { "Douala", 6, 26.7, 267 },
    { "Dubai", 5, 26.9, 269 },
    { "Dublin", 6, 9.8, 98 },
    { "Dunedin", 7, 11.1, 111 },
    { "Durban", 6, 20.6, 206 },
    { "Dushanbe", 8, 14.7, 147 },
    { "Edinburgh", 9, 9.3, 93 },
    { "Edmonton", 8, 4.2, 42 },
    { "El Paso", 7, 18.1, 181 },
    { "Entebbe", 7, 21.0, 210 },
    { "Erbil", 5, 19.5, 195 },
    { "Erzurum", 7, 5.1, 51 },
    { "Fairbanks", 9, -2.3, -23 },
    { "Fianarantsoa", 12, 17.9, 179 },
    { "Flores,  Pet\303\251n", 15, 26.4, 264 },
    { "Frankfurt", 9, 10.6, 106 },
    { "Fresno", 6, 17.9, 179 },
    { "Fukuoka", 7, 17.0, 170 },
    { "Gab\303\250s", 6, 19.5, 195 },
    { "Gaborone", 8, 21.0, 210 },
    { "Gagnoa", 6, 26.0, 260 },
    { "Gangtok", 7, 15.2, 152 },
    { "Garissa", 7, 29.3, 293 },
    { "Garoua", 6, 28.3, 283 },
    { "George Town", 11, 27.9, 279 },
    { "Ghanzi", 6, 21.4, 214 },
    { "Gjoa Haven", 10, -14.4, -144 },
    { "Guadalajara", 11, 20.9, 209 },
    { "Guangzhou", 9, 22.4, 224 },
    { "Guatemala City", 14, 20.4, 204 },
    { "Halifax", 7, 7.5, 75 },
    { "Hamburg", 7, 9.7, 97 },
    { "Hamilton", 8, 13.8, 138 },
    { "Hanga Roa", 9, 20.5, 205 },
    { "Hanoi", 5, 23.6, 236 },
    { "Harare", 6, 18.4, 184 },
    { "Harbin", 6, 5.0, 50 },
    { "Hargeisa", 8, 21.7, 217 },
    { "Hat Yai", 7, 27.0, 270 },
    { "Havana", 6, 25.2, 252 },
    { "Helsinki", 8, 5.9, 59 },
    { "Heraklion", 9, 18.9, 189 },
    { "Hiroshima", 9, 16.3, 163 },
    { "Ho Chi Minh City", 16, 27.4, 274 },
    { "Hobart", 6, 12.7, 127 },
    { "Hong Kong", 9, 23.3, 233 },
    { "Honiara", 7, 26.5, 265 },
    { "Honolulu", 8, 25.4, 254 },
    { "Houston", 7, 20.8, 208 },
    { "Ifrane", 6, 11.4, 114 },
    { "Indianapolis", 12, 11.8, 118 },
    { "Iqaluit", 7, -9.3, -93 },
    { "Irkutsk", 7, 1.0, 10 },
    { "Istanbul", 8, 13.9, 139 },
    { "\304\260zmir", 6, 17.9, 179 },
    { "Jacksonville", 12, 20.3, 203 },
    { "Jakarta", 7, 26.7, 267 },
    { "Jayapura", 8, 27.0, 270 },
    { "Jerusalem", 9, 18.3, 183 },
    { "Johannesburg", 12, 15.5, 155 },
    { "Jos", 3, 22.8, 228 },
    { "Juba", 4, 27.8, 278 },
    { "Kabul", 5, 12.1, 121 },
    { "Kampala", 7, 20.0, 200 },
    { "Kandi", 5, 27.7, 277 },
    { "Kankan", 6, 26.5, 265 },
    { "Kano", 4, 26.4, 264 },
    { "Kansas City", 11, 12.5, 125 },
    { "Karachi", 7, 26.0, 260 },
    { "Karonga", 7, 24.4, 244 },
    { "Kathmandu", 9, 18.3, 183 },
    { "Khartoum", 8, 29.9, 299 },
    { "Kingston", 8, 27.4, 274 },
    { "Kinshasa", 8, 25.3, 253 },
    { "Kolkata", 7, 26.7, 267 },
    { "Kuala Lumpur", 12, 27.3, 273 },
    { "Kumasi", 6, 26.0, 260 },
    { "Kunming", 7, 15.7, 157 },
    { "Kuopio", 6, 3.4, 34 },
    { "Kuwait City", 11, 25.7, 257 },
    { "Kyiv", 4, 8.4, 84 },
    { "Kyoto", 5, 15.8, 158 },
    { "La Ceiba", 8, 26.2, 262 },
    { "La Paz", 6, 23.7, 237 },
    { "Lagos", 5, 26.8, 268 },
    { "Lahore", 6, 24.3, 243 },
    { "Lake Havasu City", 16, 23.7, 237 },
    { "Lake Tekapo", 11, 8.7, 87 },
    { "Las Palmas de Gran Canaria", 26, 21.2, 212 },
    { "Las Vegas", 9, 20.3, 203 },
    { "Launceston", 10, 13.1, 131 },
    { "Lhasa", 5, 7.6, 76 },
    { "Libreville", 10, 25.9, 259 },
    { "Lisbon", 6, 17.5, 175 },
    { "Livingstone", 11, 21.8, 218 },
    { "Ljubljana", 9, 10.9, 109 },
    { "Lodwar", 6, 29.3, 293 },
    { "Lom\303\251", 5, 26.9, 269 },
    { "London", 6, 11.3, 113 },
    { "Los Angeles", 11, 18.6, 186 },
    { "Louisville", 10, 13.9, 139 },
    { "Luanda", 6, 25.8, 258 },
    { "Lubumbashi", 10, 20.8, 208 },
    { "Lusaka", 6, 19.9, 199 },
    { "Luxembourg City", 15, 9.3, 93 },
    { "Lviv", 4, 7.8, 78 },
    { "Lyon", 4, 12.5, 125 },
    { "Madrid", 6, 15.0, 150 },
    { "Mahajanga", 9, 26.3, 263 },
    { "Makassar", 8, 26.7, 267 },
    { "Makurdi", 7, 26.0, 260 },
    { "Malabo", 6, 26.3, 263 },
    { "Mal\303\251", 5, 28.0, 280 },
    { "Managua", 7, 27.3, 273 },
    { "Manama", 6, 26.5, 265 },
    { "Mandalay", 8, 28.0, 280 },
    { "Mango", 5, 28.1, 281 },
    { "Manila", 6, 28.4, 284 },
    { "Maputo", 6, 22.8, 228 },
    { "Marrakesh", 9, 19.6, 196 },
    { "Marseille", 9, 15.8, 158 },
    { "Maun", 4, 22.4, 224 },
    { "Medan", 5, 26.5, 265 },
    { "Mek'ele", 7, 22.7, 227 },
    { "Melbourne", 9, 15.1, 151 },
    { "Memphis", 7, 17.2, 172 },
    { "Mexicali", 8, 23.1, 231 },
    { "Mexico City", 11, 17.5, 175 },
    { "Miami", 5, 24.9, 249 },
    { "Milan", 5, 13.0, 130 },
    { "Milwaukee", 9, 8.9, 89 },
    { "Minneapolis", 11, 7.8, 78 },
    { "Minsk", 5, 6.7, 67 },
    { "Mogadishu", 9, 27.1, 271 },
    { "Mombasa", 7, 26.3, 263 },
    { "Monaco", 6, 16.4, 164 },
    { "Moncton", 7, 6.1, 61 },
    { "Monterrey", 9, 22.3, 223 },
    { "Montreal", 8, 6.8, 68 },
    { "Moscow", 6, 5.8, 58 },
    { "Mumbai", 6, 27.1, 271 },
    { "Murmansk", 8, 0.6, 6 },
    { "Muscat", 6, 28.0, 280 },
    { "Mzuzu", 5, 17.7, 177 },
    { "N'Djamena", 9, 28.3, 283 },
    { "Naha", 4, 23.1, 231 },
    { "Nairobi", 7, 17.8, 178 },
    { "Nakhon Ratchasima", 17, 27.3, 273 },
    { "Napier", 6, 14.6, 146 },
    { "Napoli", 6, 15.9, 159 },
    { "Nashville", 9, 15.4, 154 },
    { "Nassau", 6, 24.6, 246 },
    { "Ndola", 5, 20.3, 203 },
    { "New Delhi", 9, 25.0, 250 },
    { "New Orleans", 11, 20.7, 207 },
    { "New York City", 13, 12.9, 129 },
    { "Ngaound\303\251r\303\251", 12, 22.0, 220 },
    { "Niamey", 6, 29.3, 293 },
    { "Nicosia", 7, 19.7, 197 },
    { "Niigata", 7, 13.9, 139 },
    { "Nouadhibou", 10, 21.3, 213 },
    { "Nouakchott", 10, 25.7, 257 },
    { "Novosibirsk", 11, 1.7, 17 },
    { "Nuuk", 4, -1.4, -14 },
    { "Odesa", 5, 10.7, 107 },
    { "Odienn\303\251", 8, 26.0, 260 },
    { "Oklahoma City", 13, 15.9, 159 },
    { "Omaha", 5, 10.6, 106 },
    { "Oranjestad", 10, 28.1, 281 },
    { "Oslo", 4, 5.7, 57 },
    { "Ottawa", 6, 6.6, 66 },
    { "Ouagadougou", 11, 28.3, 283 },
    { "Ouahigouya", 10, 28.6, 286 },
    { "Ouarzazate", 10, 18.9, 189 },
    { "Oulu", 4, 2.7, 27 },
    { "Palembang", 9, 27.3, 273 },
    { "Palermo", 7, 18.5, 185 },
    { "Palm Springs", 12, 24.5, 245 },
    { "Palmerston North", 16, 13.2, 132 },
    { "Panama City", 11, 28.0, 280 },
    { "Parakou", 7, 26.8, 268 },
    { "Paris", 5, 12.3, 123 },
    { "Perth", 5, 18.7, 187 },
    { "Petropavlovsk-Kamchatsky", 24, 1.9, 19 },
    { "Philadelphia", 12, 13.2, 132 },
    { "Phnom Penh", 10, 28.3, 283 },
    { "Phoenix", 7, 23.9, 239 },
    { "Pittsburgh", 10, 10.8, 108 },
    { "Podgorica", 9, 15.3, 153 },
    { "Pointe-Noire", 12, 26.1, 261 },
    { "Pontianak", 9, 27.7, 277 },
    { "Port Moresby", 12, 26.9, 269 },
    { "Port Sudan", 10, 28.4, 284 },
    { "Port Vila", 9, 24.3, 243 },
    { "Port-Gentil", 11, 26.0, 260 },
    { "Portland (OR)", 13, 12.4, 124 },
    { "Porto", 5, 15.7, 157 },
    { "Prague", 6, 8.4, 84 },
    { "Praia", 5, 24.4, 244 },
    { "Pretoria", 8, 18.2, 182 },
    { "Pyongyang", 9, 10.8, 108 },
    { "Rabat", 5, 17.2, 172 },
    { "Rangpur", 7, 24.4, 244 },
    { "Reggane", 7, 28.3, 283 },
    { "Reykjav\303\255k", 10, 4.3, 43 },
    { "Riga", 4, 6.2, 62 },
    { "Riyadh", 6, 26.0, 260 },
    { "Rome", 4, 15.2, 152 },
    { "Roseau", 6, 26.2, 262 },
    { "Rostov-on-Don", 13, 9.9, 99 },
    { "Sacramento", 10, 16.3, 163 },
    { "Saint Petersburg", 16, 5.8, 58 },
    { "Saint-Pierre", 12, 5.7, 57 },
    { "Salt Lake City", 14, 11.6, 116 },
    { "San Antonio", 11, 20.8, 208 },
    { "San Diego", 9, 17.8, 178 },
    { "San Francisco", 13, 14.6, 146 },
    { "San Jose", 8, 16.4, 164 },
    { "San Jos\303\251", 9, 22.6, 226 },
    { "San Juan", 8, 27.2, 272 },
    { "San Salvador", 12, 23.1, 231 },
    { "Sana'a", 6, 20.0, 200 },
    { "Santo Domingo", 13, 25.9, 259 },
    { "Sapporo", 7, 8.9, 89 },
    { "Sarajevo", 8, 10.1, 101 },
    { "Saskatoon", 9, 3.3, 33 },
    { "Seattle", 7, 11.3, 113 },
    { "S\303\251gou", 6, 28.0, 280 },
    { "Seoul", 5, 12.5, 125 },
    { "Seville", 7, 19.2, 192 },
    { "Shanghai", 8, 16.7, 167 },
    { "Singapore", 9, 27.0, 270 },
    { "Skopje", 6, 12.4, 124 },
    { "Sochi", 5, 14.2, 142 },
    { "Sofia", 5, 10.6, 106 },
    { "Sokoto", 6, 28.0, 280 },
    { "Split", 5, 16.1, 161 },
    { "St. John's", 10, 5.0, 50 },
    { "St. Louis", 9, 13.9, 139 },
    { "Stockholm", 9, 6.6, 66 },
    { "Surabaya", 8, 27.1, 271 },
    { "Suva", 4, 25.6, 256 },
    { "Suwa\305\202ki", 8, 7.2, 72 },
    { "Sydney", 6, 17.7, 177 },
    { "Tabora", 6, 23.0, 230 },
    { "Tabriz", 6, 12.6, 126 },
    { "Taipei", 6, 23.0, 230 },
    { "Tallinn", 7, 6.4, 64 },
    { "Tamale", 6, 27.9, 279 },
    { "Tamanrasset", 11, 21.7, 217 },
    { "Tampa", 5, 22.9, 229 },
    { "Tashkent", 8, 14.8, 148 },
    { "Tauranga", 8, 14.8, 148 },
    { "Tbilisi", 7, 12.9, 129 },
    { "Tegucigalpa", 11, 21.7, 217 },
    { "Tehran", 6, 17.0, 170 },
    { "Tel Aviv", 8, 20.0, 200 },
    { "Thessaloniki", 12, 16.0, 160 },
    { "Thi\303\250s", 6, 24.0, 240 },
    { "Tijuana", 7, 17.8, 178 },
    { "Timbuktu", 8, 28.0, 280 },
    { "Tirana", 6, 15.2, 152 },
    { "Toamasina", 9, 23.4, 234 },
    { "Tokyo", 5, 15.4, 154 },
    { "Toliara", 7, 24.1, 241 },
    { "Toluca", 6, 12.4, 124 },
    { "Toronto", 7, 9.4, 94 },
    { "Tripoli", 7, 20.0, 200 },
    { "Troms\303\270", 7, 2.9, 29 },
    { "Tucson", 6, 20.9, 209 },
    { "Tunis", 5, 18.4, 184 },
    { "Ulaanbaatar", 11, -0.4, -4 },
    { "Upington", 8, 20.4, 204 },
    { "\303\234r\303\274mqi", 8, 7.4, 74 },
    { "Vaduz", 5, 10.1, 101 },
    { "Valencia", 8, 18.3, 183 },
    { "Valletta", 8, 18.8, 188 },
    { "Vancouver", 9, 10.4, 104 },
    { "Veracruz", 8, 25.4, 254 },
    { "Vienna", 6, 10.4, 104 },
    { "Vientiane", 9, 25.9, 259 },
    { "Villahermosa", 12, 27.1, 271 },
    { "Vilnius", 7, 6.0, 60 },
    { "Virginia Beach", 14, 15.8, 158 },
    { "Vladivostok", 11, 4.9, 49 },
    { "Warsaw", 6, 8.5, 85 },
    { "Washington, D.C.", 16, 14.6, 146 },
    { "Wau", 3, 27.8, 278 },
    { "Wellington", 10, 12.9, 129 },
    { "Whitehorse", 10, -0.1, -1 },
    { "Wichita", 7, 13.9, 139 },
    { "Willemstad", 10, 28.0, 280 },
    { "Winnipeg", 8, 3.0, 30 },
    { "Wroc\305\202aw", 8, 9.6, 96 },
    { "Xi'an", 5, 14.1, 141 },
    { "Yakutsk", 7, -8.8, -88 },
    { "Yangon", 6, 27.5, 275 },
    { "Yaound\303\251", 8, 23.8, 238 },
    { "Yellowknife", 11, -4.3, -43 },
    { "Yerevan", 7, 12.4, 124 },
    { "Yinchuan", 8, 9.0, 90 },
    { "Zagreb", 6, 10.7, 107 },
    { "Zanzibar City", 13, 26.0, 260 },
    { "Z\303\274rich", 7, 9.3, 93 }
};

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

typedef struct {
    uint64_t s[4];
    int has_spare;
    double spare;
} Rng;

static void rng_init(Rng *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
    r->has_spare = 0;
    r->spare = 0.0;
}

static inline uint64_t rng_next_u64(Rng *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

// Uniform in (0, 1]
static inline double rng_uniform_pos(Rng *r) {
    return ((rng_next_u64(r) >> 11) + 1.0) * (1.0 / 9007199254740992.0);
}

static inline double rng_gaussian(Rng *r, double mean, double stddev) {
    if (r->has_spare) {
        r->has_spare = 0;
        return mean + stddev * r->spare;
    }
    double u1 = rng_uniform_pos(r);
    double u2 = (rng_next_u64(r) >> 11) * (1.0 / 9007199254740992.0);
    double mag = sqrt(-2.0 * log(u1));
    double angle = 6.28318530717958647692 * u2;
    r->spare = mag * sin(angle);
    r->has_spare = 1;
    return mean + stddev * (mag * cos(angle));
}

static inline int format_temp(char *dst, int32_t t) {
    int n = 0;
    if (t < 0) {
        dst[n++] = '-';
        t = -t;
    }
    int whole = t / 10;
    int frac = t - whole * 10;
    if (whole >= 10) {
        int tens = whole / 10;
        dst[n++] = (char)('0' + tens);
        dst[n++] = (char)('0' + (whole - tens * 10));
    } else {
        dst[n++] = (char)('0' + whole);
    }
    dst[n++] = '.';
    dst[n++] = (char)('0' + frac);
    dst[n++] = '\n';
    return n;
}

typedef struct {
    int tid;
    uint64_t rows;
    int fd;
    char *tmp_path;
    uint64_t bytes_written;
} GenWorker;

static void *gen_worker_fn(void *arg) {
    GenWorker *w = (GenWorker *)arg;
    Rng rng;
    rng_init(&rng, 0x1B2C2026ULL + (uint64_t)w->tid * 0x9E3779B97F4A7C15ULL);
    const size_t BUF_CAP = 4 * 1024 * 1024;
    char *buf = (char *)malloc(BUF_CAP + 256);
    if (!buf) abort();
    size_t fill = 0;
    uint64_t total_bytes = 0;

    for (uint64_t i = 0; i < w->rows; i++) {
        // Unbiased Lemire fast range [0, 413)
        uint64_t x = rng_next_u64(&rng);
        uint32_t idx = (uint32_t)(((__uint128_t)x * 413ULL) >> 64);
        const Station *st = &STATIONS[idx];
        memcpy(buf + fill, st->name, st->len);
        fill += st->len;
        buf[fill++] = ';';

        double g = rng_gaussian(&rng, st->mean, 10.0);
        int32_t tenths = (int32_t)floor(g * 10.0 + 0.5);
        if (tenths < -999) tenths = -999;
        if (tenths > 999) tenths = 999;
        fill += (size_t)format_temp(buf + fill, tenths);

        if (fill >= BUF_CAP) {
            ssize_t wr = write(w->fd, buf, fill);
            if (wr != (ssize_t)fill) { perror("write"); abort(); }
            total_bytes += fill;
            fill = 0;
        }
    }
    if (fill > 0) {
        ssize_t wr = write(w->fd, buf, fill);
        if (wr != (ssize_t)fill) { perror("write"); abort(); }
        total_bytes += fill;
    }
    free(buf);
    w->bytes_written = total_bytes;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <num_rows> <out_path>\n", argv[0]);
        return 1;
    }
    uint64_t total_rows = strtoull(argv[1], NULL, 10);
    const char *out_path = argv[2];
    const int NW = 8;

    // Generate thread0 directly into out_path and threads 1..7 into temporary shard files, then splice/copy_file_range in order and unlink shards so peak extra disk is minimal!
    int out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror("open out"); return 1; }

    GenWorker workers[NW];
    pthread_t tids[NW];
    uint64_t base = total_rows / NW;
    uint64_t rem = total_rows % NW;

    for (int i = 0; i < NW; i++) {
        workers[i].tid = i;
        workers[i].rows = base + ((uint64_t)i < rem ? 1 : 0);
        workers[i].bytes_written = 0;
        if (i == 0) {
            workers[i].fd = out_fd;
            workers[i].tmp_path = NULL;
        } else {
            char tmp[512];
            snprintf(tmp, sizeof(tmp), "%s.part%d", out_path, i);
            workers[i].tmp_path = strdup(tmp);
            workers[i].fd = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (workers[i].fd < 0) { perror("open shard"); return 1; }
        }
        pthread_create(&tids[i], NULL, gen_worker_fn, &workers[i]);
    }
    for (int i = 0; i < NW; i++) {
        pthread_join(tids[i], NULL);
    }

    uint64_t grand_bytes = workers[0].bytes_written;
    for (int i = 1; i < NW; i++) {
        off_t in_off = 0;
        uint64_t left = workers[i].bytes_written;
        while (left > 0) {
            size_t chunk = left > (1ULL << 26) ? (1ULL << 26) : (size_t)left;
            ssize_t copied = copy_file_range(workers[i].fd, &in_off, out_fd, NULL, chunk, 0);
            if (copied <= 0) { perror("copy_file_range"); return 1; }
            left -= (uint64_t)copied;
        }
        grand_bytes += workers[i].bytes_written;
        close(workers[i].fd);
        unlink(workers[i].tmp_path);
        free(workers[i].tmp_path);
    }
    close(out_fd);
    fprintf(stderr, "Generated %llu rows (%llu bytes, %.2f GiB) -> %s\n",
            (unsigned long long)total_rows,
            (unsigned long long)grand_bytes,
            (double)grand_bytes / (1024.0 * 1024.0 * 1024.0),
            out_path);
    return 0;
}
