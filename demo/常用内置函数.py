import time

# print('加载中', end='', flush=True)

# for i in range(5):
#     time.sleep(1)
#     print('.', end='', flush=True)



name = ('z', 'x', 'y')
ages = [22,23,24]

res = zip(name, ages)

print(type(res))
print(list(res))