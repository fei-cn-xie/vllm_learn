# sorted(target, key=xxx, re)


nums = [20,30,4,11,32]

print(sorted(nums))

print(sorted(nums, reverse=True))

print(sorted(nums, key=lambda n: len(str(n)), reverse=True))

print(nums)
