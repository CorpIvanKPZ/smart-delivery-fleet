import csv, json, random
from datetime import datetime, timedelta
from pathlib import Path

# Самостійно сформовані записи. Ці числа не є реальними спостереженнями.
def make_data():
    rng = random.Random(42)
    data = []
    start = datetime(2026, 1, 1, 8)
    for i in range(80):
        date = start + timedelta(hours=6*i)
        distance = round(rng.uniform(1.0, 12.0), 1) # довжина варіанта маршруту, км
        traffic = rng.choice([0, 1, 2])             # немає, середній, сильний
        rain = rng.choice([0, 1])                   # ні / так
        peak = int(date.hour in (8, 14))            # умовні години навантаження
        noise = rng.uniform(-2.0, 2.0)
        target = round(5 + 2.5*distance + 4*traffic + 3*rain + 2*peak + noise, 1)
        data.append({'date': date.isoformat(timespec='minutes'), 'distance_km': distance,
                     'traffic': traffic, 'rain': rain, 'peak': peak, 'actual_min': target})
    return data

FEATURES = ['distance_km', 'traffic', 'rain', 'peak']
def average(values): return sum(values)/len(values)
def train_tree(rows, depth=0, max_depth=4, min_leaf=3):
    targets = [r['actual_min'] for r in rows]
    node = {'prediction': average(targets)}
    if depth >= max_depth or len(rows) < 2*min_leaf: return node
    best = None
    for feature in FEATURES:
        values = sorted(set(r[feature] for r in rows))
        for a, b in zip(values, values[1:]):
            threshold = (a+b)/2
            left = [r for r in rows if r[feature] <= threshold]
            right = [r for r in rows if r[feature] > threshold]
            if min(len(left), len(right)) < min_leaf: continue
            error = sum((r['actual_min']-average([x['actual_min'] for x in group]))**2
                        for group in (left,right) for r in group)
            if best is None or error < best[0]: best = (error,feature,threshold,left,right)
    if best is not None:
        _,feature,threshold,left,right=best
        node.update(feature=feature, threshold=threshold,
                    left=train_tree(left,depth+1,max_depth,min_leaf),
                    right=train_tree(right,depth+1,max_depth,min_leaf))
    return node

def predict(tree, x):
    while 'feature' in tree:
        tree = tree['left'] if x[tree['feature']] <= tree['threshold'] else tree['right']
    return tree['prediction']

def predict_for_system(tree, x, gps_age_min, road_age_min):
    # Умовні пороги з ПР-3, їх потрібно перевірити у реальній системі.
    if tree is None or gps_age_min is None or road_age_min is None:
        return {'status':'недоступно', 'minutes':None, 'action':'черга диспетчера'}
    if gps_age_min < 0 or road_age_min < 0 or gps_age_min > 5 or road_age_min > 5:
        return {'status':'недоступно', 'minutes':None, 'action':'черга диспетчера'}
    if any(k not in x or x[k] is None for k in FEATURES):
        return {'status':'недоступно', 'minutes':None, 'action':'черга диспетчера'}
    if not (1 <= x['distance_km'] <= 12 and x['traffic'] in (0,1,2) and x['rain'] in (0,1) and x['peak'] in (0,1)):
        return {'status':'недоступно', 'minutes':None, 'action':'черга диспетчера'}
    return {'status':'ok', 'minutes':round(predict(tree,x),1), 'action':'передати маршрутизації'}

data = make_data()
train, test = data[:64], data[64:]  # за часом, без перемішування
model = train_tree(train)
results=[]
for row in test:
    result=predict_for_system(model,row,gps_age_min=2,road_age_min=3)
    pred=result['minutes']
    error=abs(pred-row['actual_min'])
    results.append({'date':row['date'], 'distance_km':row['distance_km'], 'traffic':row['traffic'],
                    'rain':row['rain'], 'peak':row['peak'], 'actual_min':row['actual_min'],
                    'predicted_min':pred, 'error_min':round(error,1), 'correct':error <= 5})
mae=sum(abs(r['predicted_min']-r['actual_min']) for r in results)/len(results)
passed=sum(r['correct'] for r in results)
print('Записів:',len(data),'навчальних:',len(train),'тестових:',len(test))
print('Дата; км; затор; дощ; пік; очікувано; прогноз; похибка; коректно')
for r in results:
    print(f"{r['date']}; {r['distance_km']}; {r['traffic']}; {r['rain']}; {r['peak']}; {r['actual_min']}; {r['predicted_min']}; {r['error_min']}; {'так' if r['correct'] else 'ні'}")
print(f'MAE: {mae:.2f} хв; у межах 5 хв: {passed}/{len(results)}')
print('Приклад передачі:',predict_for_system(model,test[0],2,3))
print('Застарілий GPS:',predict_for_system(model,test[0],8,3))
print('Відсутня модель:',predict_for_system(None,test[0],2,3))
if __name__ == '__main__':
    base=Path(__file__).resolve().parent
    with (base/'тестові_результати.json').open('w',encoding='utf-8') as f:
        json.dump({'records':len(data),'train':len(train),'test':len(test),'mae':mae,'passed':passed,'results':results},f,ensure_ascii=False,indent=2)
    with (base/'умовні_дані.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys());writer.writeheader();writer.writerows(data)
