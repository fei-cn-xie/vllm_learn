

nums = [10, 20, 30]

res = map(lambda x: x*10, nums)

print(list(res))


lis = [2,3,4,5,5]

res = filter(lambda n: n > 3, lis)

print(list(res))
print(list(res))

names = ['', 'zs', 'lis', None]

res = filter(lambda n: n, names)

print(list(res))