import json
import random
import datetime
from faker import Faker

fake = Faker("id_ID")

# Kode bandara (IATA)
iata_codes = {
    "Jakarta": "CGK",
    "Surabaya": "SUB",
    "Bali": "DPS",
    "Medan": "KNO",
    "Makassar": "UPG",
    "Yogyakarta": "YIA",
    "Bandung": "BDO",
    "Semarang": "SRG",
    "Pontianak": "PNK"
}

# Format tanggal campuran
date_formats = [
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d/%m/%Y",
    "besok",
    "lusa",
    "minggu depan",
    "bulan depan"
]

classes = ["economy", "premium economy", "business", "first"]

templates = [
    "Tolong carikan tiket dari {origin} ke {destination} tanggal {date} untuk {adult} dewasa, {child} anak, dan {infant} bayi kelas {cls}",
    "Pesan tiket pesawat {origin} ke {destination} berangkat {date} untuk {adult} orang dewasa, {child} anak-anak, {infant} bayi, kelas {cls}",
    "Cari penerbangan dari {origin} ke {destination} tanggal {date}, {adult} dewasa, {child} anak, {infant} bayi, kelas {cls}",
    "Saya mau pesan tiket {origin} ke {destination} {date} untuk {adult} dewasa, {child} anak, {infant} bayi, kelas {cls}"
]

dataset = []

for _ in range(5000):
    # Pilih kota asal dan tujuan
    origin = random.choice(list(iata_codes.keys()))
    destination = random.choice([d for d in iata_codes.keys() if d != origin])

    # Generate tanggal keberangkatan acak
    departure_date = fake.date_between(start_date="+1d", end_date="+180d")
    chosen_format = random.choice(date_formats)
    if chosen_format in ["besok", "lusa", "minggu depan", "bulan depan"]:
        departure_str = chosen_format
    else:
        departure_str = departure_date.strftime(chosen_format)

    # Return date opsional
    return_date = None
    # if random.random() < 0.3:
    #     return_date_obj = departure_date + datetime.timedelta(days=random.randint(1, 14))
    #     chosen_return_format = random.choice(date_formats)
    #     if chosen_return_format in ["besok", "lusa", "minggu depan", "bulan depan"]:
    #         return_date = chosen_return_format
    #     else:
    #         return_date = return_date_obj.strftime(chosen_return_format)

    # Jumlah penumpang acak
    adult = random.randint(1, 9)
    child = random.randint(0, adult)
    infant = random.randint(0, adult)

    # Pilih kelas penerbangan
    flight_class = random.choice(classes)

    # 60% full sentence, 40% short code format
    if random.random() < 0.6:
        text = random.choice(templates).format(
            origin=origin,
            destination=destination,
            date=departure_str,
            adult=adult,
            child=child,
            infant=infant,
            cls=flight_class
        )
    else:
        text = f"{iata_codes[origin]} {iata_codes[destination]} {departure_str} {adult} adult {child} child {infant} infant"

    dataset.append({
        "text": text,
        "intent": "book_flight",
        "entities": {
            "origin": origin,
            "destination": destination,
            "departureDate": departure_str,
            "returnDate": return_date,
            "adult": adult,
            "child": child,
            "infant": infant,
            "class": flight_class
        }
    })

# Simpan file JSON
with open("id-book_flight-extended.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print("Dataset berhasil dibuat! -> id-book_flight-extended.json")
