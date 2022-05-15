Query，Key，Value的概念取自于信息检索系统，举个简单的搜索的例子来说。当你在某电商平台搜索某件商品（年轻女士冬季穿的红色薄款羽绒服）时，你在**搜索引擎上输入的内容便是Query，然后搜索引擎根据Query为你匹配Key（例如商品的种类，颜色，描述等**），然后根**据Query和Key的相似度得到匹配的内容（Value**)。
来源：https://zhuanlan.zhihu.com/p/48508221
可以参考下图，每一个单词都有QKV这三个向量，这里运用了注意力机制，也有是会去求其他单词和该单词的匹配度，那Q表示的就是与我这个单词相匹配的单词的属性，K就表示我这个单词的本身的属性，V表示的是我这个单词的包含的信息本身。

这三个向量都是对embedding线性运算得到的，其实就是一个矩阵乘法。参考第二张图。

![image](https://user-images.githubusercontent.com/12657295/168474429-2db555ff-4450-42f2-bac2-a9a9aab4bf66.png)

![image](https://user-images.githubusercontent.com/12657295/168474449-2009bf78-8aea-40ce-b44c-9a91357a919a.png)

————————————————
版权声明：本文为CSDN博主「yrk0556」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/yrk0556/article/details/113880985
############################
##########################

Attention中Q、K、V是什么？
首先Attention的任务是获取局部关注的信息。Attention的引入让我们知道输入数据中，哪些地方更值得关注。
对于Q(uery)、K(ey)、V(alue)的解释，知其然而知其所以然。
首先**Q、K、V都源于输入特征本身，是根据输入特征产生的向量**，但目前我们现在无需关注是如何产生这组向量的。
V可以看做表示单个输入特征的向量。当我们直接把一组V输入到网络中进行训练，那这个网络就是没有引入Attention的网络。但如果引入Attention，需要将这组V分别乘以一组权重W(Q,K)，那么就可以做到关注局部的输入特征。
**W(Q,K)是什么？W(Q,K)是计算Q、K之间的相似度。常见的方式有dot-product attention和additive attention，前者是点积运算，后者是通过一个hidden layer的网络计算**。
即：V是表示输入特征的向量，Q、K是计算Attention权重的特征向量。它们都是由输入特征得到的。Attention(Q,K,V)是根据关注程度对V乘以相应权重。
Attention机制中的Q,K,V即是，我们对当前的Query和所有的Key计算相似度，将这个相似度值通过Softmax层进行得到一组权重，根据这组权重与对应Value的乘积求和得到Attention下的Value值。

![image](https://user-images.githubusercontent.com/12657295/168474791-929ee3bf-4a3f-4bd5-a908-bee34309e3eb.png)
和这个图表现出的一样。QKV这种可以算作Attention机制中最基本的思想。

示例1 Self-Attention之打野捉上单被反杀了怎么办
大部分人在讲Attention时都会讲到Self-Attention，毕竟这也是经典了。
而当我们打游戏出现打野来上被他反杀这种现象时，我们的第一反应是：在NLP中，我们能否通过语言理解去做到，这个他指的是上单还是打野？

![image](https://user-images.githubusercontent.com/12657295/168474906-759299a7-30f5-4341-b7fa-f3f285ef6a0c.png)


么在Self-Attention中的做法是：
1、根据这个句子得到打野、上、他的embedding，在下图表示为e 1 、 e 2 、 e 3 e_{1}、e_{2}、e_{3}e 
1
​
 、e 
2
​
 、e 
3
​
  。
2、将e通过不同的线性变换Q、K、V。（注意理解：所有的e到Q或K或V都采取相同的线性变换，而e到Q和K和V采取不同的线性变换。）实际上这里把Q、K、V都看做与e一样的话可能更好理解。
3、根据Q 3 Q_{3}Q 
3
​
 分别与K 1 、 K 2 K_{1}、K_{2}K 
1
​
 、K 
2
​
 计算相似程度即Attention值，得到A 1 , 3 、 A 2 , 3 A_{1,3}、A_{2,3}A 
1,3
​
 、A 
2,3
​
 。
4、A t t e n t i o n V 3 = ( A 1 , 3 + A 2 , 3 + 1 ) ⋅ V 3 Attention V_{3}=(A_{1,3}+A_{2,3}+1)\cdot V _{3}AttentionV 
3
​
 =(A 
1,3
​
 +A 
2,3
​
 +1)⋅V 
3
​
 。
A t t e n t i o n V 3 Attention V_{3}AttentionV 
3
​
 向量中包括了这样的信息：他更可能指代上单，而不是打野。
总结：这里的Q、K、V是根据单词embedding的线性变换得到的。
图有点丑抱歉


示例2 推荐系统之NASR——我们更关注哪些用户历史数据
用电影这个事例来解释：在一个人的观影生涯中，观看影片的顺序是比较重要的。当推荐系统对某人推荐电影时，这一点就很重要了：我们有这个人观影数据，该怎么判断他看过的哪些电影对他当前的偏好影响最大？
下图是NASR的模型，但我们只需要关注到Attention的部分（红色方框）。


![image](https://user-images.githubusercontent.com/12657295/168475092-8bdba5a6-3829-4370-b14f-05e9540389c5.png)

我们知道RNN网络可以对序列进行建模。这里的Attention即是：通过RNN网络获得整个序列的建模ht，然后计算ht与hi(i=1,2,3…)的相似度，再而计算相应Attention权重。
这里的Q：整个序列向量ht。K：部分序列(1~i)向量hi 。V：部分序列(1~i)向量hi。
如果hi与ht相似度高，代表序列(1~i)在整个序列建模中起到了重要的作用。
得到的Attention V 向量则包括了用户对哪些观看过的电影更感兴趣的信息。


![image](https://user-images.githubusercontent.com/12657295/168475107-f66e6763-5f7c-4410-9140-6d33e7483ef2.png)


结果可以理解为最近的观看的电影通常很重要，以前观看的电影也偶尔会很重要
————————————————
版权声明：本文为CSDN博主「Rulcy」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/weixin_44371912/article/details/116278561
————————————————
版权声明：本文为CSDN博主「Rulcy」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/weixin_44371912/article/details/116278561
