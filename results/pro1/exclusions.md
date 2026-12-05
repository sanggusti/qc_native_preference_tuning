# pro1 exclusion audit

## number_words

Item gsm8k-test-00000 names ['four', 'three']:

> Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?

Perturbing the digit literals while the words stay would desynchronize
the item, so it passes through unchanged.

## digits_not_parallel

Item gsm8k-test-00032 (id):

> en: John takes care of 10 dogs.  Each dog takes .5 hours a day to walk and take care of their business.  How many hours a week does he spend taking care of dogs?

> id: John merawat 10 ekor anjing. Setiap anjing membutuhkan 0,5 jam per hari untuk diajak berjalan-jalan dan mengurus keperluannya. Berapa jam dalam seminggu yang ia habiskan untuk merawat anjing-anjing tersebut?

Item gsm8k-test-00006 (jv):

> en: Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?

> jv: Toulouse duwe wedhus ping pindho luwih akeh tinimbang Charleston. Charleston duwe wedhus ping papat luwih akeh tinimbang Seattle. Pira gunggunge wedhus Toulouse, Charleston, lan Seattle yen Seattle duwe 20 wedhus?

Item gsm8k-test-00032 (su):

> en: John takes care of 10 dogs.  Each dog takes .5 hours a day to walk and take care of their business.  How many hours a week does he spend taking care of dogs?

> su: John ngurus 10 anjing. Unggal anjing butuh 0.5 jam sapoé pikeun dijakalan jeung ngurus kabutuhanna. Sabaraha jam saminggu manéhna spend pikeun ngurus anjing?

## no_expression

Unusable last-expression runs (fragment, zero divisor, or none):

- gsm8k-test-00024: '*25'
- gsm8k-test-00043: '/5'
- gsm8k-test-00052: '7.5 / .5'
- gsm8k-test-00088: None
- gsm8k-test-00108: '100/2'
- gsm8k-test-00173: '000/'
- gsm8k-test-00237: '30*'
- gsm8k-test-00244: '24-5-10-2+'
- gsm8k-test-00266: '400 000 -'
- gsm8k-test-00308: '4 +'
- gsm8k-test-00314: '105(2/7)'
- gsm8k-test-00360: '2*'
- gsm8k-test-00387: '12 +'
- gsm8k-test-00427: '100/(2/3)'
- gsm8k-test-00433: '(1/4)24'
- gsm8k-test-00440: '2(40+9)'
- gsm8k-test-00452: '150/3'
- gsm8k-test-00511: '210-'
- gsm8k-test-00519: '40+2(120)'
- gsm8k-test-00693: '1-'
- gsm8k-test-00798: '230-'
- gsm8k-test-00806: '* 100'
- gsm8k-test-00825: '3(47)+12'
- gsm8k-test-00873: '12.48 -'
- gsm8k-test-00928: '300/5'
- gsm8k-test-00963: '4(40)-13'
- gsm8k-test-01033: '2/'
- gsm8k-test-01173: '1/'
- gsm8k-test-01182: '9000/5'
- gsm8k-test-01208: '99-'
- gsm8k-test-01231: '70/'

Zero divisors caught by the safe evaluator: ['gsm8k-test-00108', 'gsm8k-test-00452', 'gsm8k-test-00928', 'gsm8k-test-01182']
