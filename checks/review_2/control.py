"""Control of ident.py: the same test with the labels of the two non-special arms exchanged by mistake must fail."""
import sys
s = open('ident.py').read(); a = "ct.Yop(l[0:2], l[2:4], l[4:6])"; assert a in s; sys.argv = ['ident.py', 'ring7', 'McGee', 'all']; exec(s.replace(a, "ct.Yop(l[0:2], l[4:6], l[2:4])"))
