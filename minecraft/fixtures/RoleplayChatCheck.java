package local.cardinal;

import java.util.UUID;

/** Verify channel and quotation behavior without starting a server or a model. */
public final class RoleplayChatCheck {
    private static void check(boolean condition) {
        if (!condition) throw new AssertionError();
    }
    public static void main(String[] args) {
        var alice=UUID.randomUUID();
        var bob=UUID.randomUUID();
        var fables=new RoleplayChat(RoleplayChat.Profile.FABLES);
        check(fables.accept(alice,"$ic#w").feedback()!=null);
        check(fables.accept(alice,"hello").channel()==RoleplayChat.Channel.WHISPER);
        check(fables.accept(bob,"hello").channel()==RoleplayChat.Channel.IC);
        check(fables.accept(alice,"$ooc hello").feedback()!=null);
        check(fables.accept(alice,"$ic").feedback()!=null);
        var mixed=fables.accept(alice,"\"Look,\" she says.");
        check(mixed.emote() && mixed.displayed("Rowan").equals("[RP] Rowan \"Look,\" she says."));
        check(fables.accept(bob,"#contextual *rain falls").displayed("Vale").equals("[Context] rain falls"));
        var lotc=new RoleplayChat(RoleplayChat.Profile.LOTC);
        check(lotc.accept(bob,"sets down the kettle").emote());
        check(!lotc.accept(bob,"#w “Listen”").emote());
        check(lotc.accept(bob,"#ws hello").channel().global());
        check(!lotc.accept(bob,"(( hello").channel().inCharacter());
        lotc.setStyle(bob,"explicit");
        check(!lotc.accept(bob,"a plain sentence").emote());
        check(lotc.accept(bob,"*smiles").emote());
        lotc.setStyle(bob,"quotations");
        check(lotc.accept(bob,"holds up a key. \"Here.\"").emote());
        lotc.remember("one",RoleplayChat.Channel.WHISPER);
        check(lotc.reply("one")==RoleplayChat.Channel.WHISPER && lotc.reply("two")==RoleplayChat.Channel.IC);
        check(fables.range(RoleplayChat.Channel.SHOUT)==30 && lotc.range(RoleplayChat.Channel.SHOUT)==48);
        for(String cmd:new String[]{"/w","/tell","/msg","/minecraft:tell"})
            check(RoleplayChat.directText(cmd+" Rowan  Is the dock open?","Rowan").equals("Is the dock open?"));
        check(RoleplayChat.directText("/msg Other Rowan is here","Rowan")==null);
        check(RoleplayChat.directText("/msg @a hello","Rowan")==null);
        check(!lotc.receivesOoc(alice,lotc.accept(alice,"#ooc Rowanwood is ready"),"Rowan",true,10));
        check(lotc.receivesOoc(alice,lotc.accept(alice,"#ooc ready, @Rowan?"),"Rowan",false,12));
        check(!lotc.receivesOoc(alice,lotc.accept(alice,"#looc what's next?"),"Rowan",false,13));
        check(lotc.receivesOoc(alice,lotc.accept(alice,"#looc ready, Rowan?"),"Rowan",false,14));
        check(lotc.receivesOoc(alice,lotc.accept(alice,"#looc when?"),"Rowan",false,20));
        check(!lotc.receivesOoc(bob,lotc.accept(bob,"#looc when?"),"Rowan",false,21));
        check(!lotc.receivesOoc(alice,lotc.accept(alice,"#looc when?"),"Rowan",false,1300));
        System.out.println("Roleplay channel and quotation checks passed.");
    }
}
