from functools import reduce

nums = [1,2,3,4,5]

res = reduce(lambda a,b: a+b, nums)

print(res)


res = reduce(lambda a, b: a+b , nums, 200)

print(res)